"""
Deep Learning Model Architectures for Medical Image Analysis
=============================================================

An AI-Powered Clinical Decision Support System

Based on: "Medical Image Analysis and Diagnosis – An AI-Powered Clinical Decision Support System"

CNN Architectures (As per PDF):
1. VGG16 - Deep convolutional network with 16 layers
2. ResNet50 - Residual network with skip connections
3. DenseNet121 - Dense connections for feature reuse
4. EfficientNet - Scalable and efficient architecture

Implementation Features:
- Transfer Learning with ImageNet pre-trained weights
- Fine-tuning support for domain adaptation
- Binary and Multi-class classification
- Attention mechanisms for interpretability

All models are built using TensorFlow/Keras.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import (
    VGG16,
    ResNet50,
    EfficientNetB0,
    EfficientNetB3,
    DenseNet121,
    InceptionV3
)
from typing import Tuple, Optional, List, Dict
import numpy as np
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MedicalImageCNN:
    """
    Factory class for creating CNN models for medical image classification.
    
    As per PDF Methodology - Deep Learning Models:
    ==============================================
    This class implements CNN architectures specifically designed for
    medical image analysis with support for:
    
    1. Transfer Learning: Using pre-trained ImageNet weights
    2. Fine-tuning: Adapting models to medical imaging domain
    3. Binary Classification: Normal vs Abnormal
    4. Multi-class Classification: Multiple disease categories
    
    Supported Architectures (from PDF):
    - VGG16: 16-layer deep CNN, good baseline
    - ResNet50: 50-layer residual network with skip connections
    - DenseNet121: Dense connections for better feature propagation
    - EfficientNet: State-of-the-art scalable architecture
    
    Example:
        >>> # Create model for pneumonia detection (binary)
        >>> model_factory = MedicalImageCNN(input_shape=(224, 224, 3), num_classes=2)
        >>> model = model_factory.build_model("resnet50", use_pretrained=True)
        >>> model.summary()
        
        >>> # Create model for diabetic retinopathy (5 classes)
        >>> model_factory = MedicalImageCNN(num_classes=5, classification_mode="multiclass")
        >>> model = model_factory.build_model("densenet121")
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (224, 224, 3),
        num_classes: int = 2,
        dropout_rate: float = 0.5,
        l2_regularization: float = 0.0001,
        classification_mode: str = "binary"
    ):
        """
        Initialize the Medical Image CNN factory.
        
        Args:
            input_shape: Input image dimensions (H, W, C). Default: (224, 224, 3)
            num_classes: Number of output classes. Default: 2 (binary)
            dropout_rate: Dropout rate for regularization. Default: 0.5
            l2_regularization: L2 regularization strength. Default: 0.0001
            classification_mode: 'binary' or 'multiclass'. Default: 'binary'
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.l2_reg = regularizers.l2(l2_regularization)
        self.classification_mode = classification_mode
        
        # Set activation and loss based on classification mode
        if classification_mode == "binary" and num_classes == 2:
            self.final_activation = "sigmoid"
            self.loss_function = "binary_crossentropy"
            self.output_units = 1
        else:
            self.final_activation = "softmax"
            self.loss_function = "categorical_crossentropy"
            self.output_units = num_classes
            
        logger.info(f"MedicalImageCNN initialized: input_shape={input_shape}, "
                   f"num_classes={num_classes}, mode={classification_mode}")
        
    def build_model(
        self,
        architecture: str = "resnet50",
        use_pretrained: bool = True,
        freeze_base: bool = True
    ) -> keras.Model:
        """
        Build a CNN model with specified architecture.
        
        As per PDF - Transfer Learning Approach:
        Models are initialized with ImageNet pre-trained weights
        and fine-tuned on medical imaging datasets.
        
        Args:
            architecture: Model architecture name
                Options: 'custom_cnn', 'vgg16', 'resnet50', 'densenet121', 
                        'efficientnet_b0', 'efficientnet_b3', 'attention_cnn'
            use_pretrained: Use ImageNet pretrained weights. Default: True
            freeze_base: Freeze base model layers initially. Default: True
            
        Returns:
            Compiled Keras model ready for training
        """
        architecture = architecture.lower()
        logger.info(f"Building model: {architecture}, pretrained={use_pretrained}")
        
        if architecture == "custom_cnn":
            return self._build_custom_cnn()
        elif architecture == "vgg16":
            return self._build_transfer_model(VGG16, use_pretrained, freeze_base, "VGG16")
        elif architecture == "resnet50":
            return self._build_transfer_model(ResNet50, use_pretrained, freeze_base, "ResNet50")
        elif architecture == "efficientnet_b0":
            return self._build_transfer_model(EfficientNetB0, use_pretrained, freeze_base, "EfficientNetB0")
        elif architecture == "efficientnet_b3":
            return self._build_transfer_model(EfficientNetB3, use_pretrained, freeze_base, "EfficientNetB3")
        elif architecture == "densenet121":
            return self._build_transfer_model(DenseNet121, use_pretrained, freeze_base, "DenseNet121")
        elif architecture == "inception_v3":
            return self._build_transfer_model(InceptionV3, use_pretrained, freeze_base, "InceptionV3")
        elif architecture == "attention_cnn":
            return self._build_attention_cnn()
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
    
    def _build_custom_cnn(self) -> keras.Model:
        """
        Build a custom CNN architecture optimized for medical image analysis.
        
        Architecture:
        - 4 Convolutional blocks with increasing filters
        - Batch Normalization for stable training
        - MaxPooling for spatial reduction
        - Global Average Pooling to reduce parameters
        - Dense layers with Dropout for classification
        
        This architecture is:
        - Lightweight (~2M parameters)
        - Fast to train
        - Good baseline performance
        """
        model = models.Sequential([
            # Input Layer
            layers.Input(shape=self.input_shape),
            
            # ============================================================
            # BLOCK 1: Initial feature extraction
            # 32 filters to capture low-level features (edges, textures)
            # ============================================================
            layers.Conv2D(
                32, (3, 3), 
                padding="same", 
                kernel_regularizer=self.l2_reg,
                name="conv1_1"
            ),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(
                32, (3, 3), 
                padding="same", 
                kernel_regularizer=self.l2_reg,
                name="conv1_2"
            ),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),  # 224 -> 112
            
            # ============================================================
            # BLOCK 2: Intermediate features
            # 64 filters to capture shapes and patterns
            # ============================================================
            layers.Conv2D(
                64, (3, 3), 
                padding="same", 
                kernel_regularizer=self.l2_reg,
                name="conv2_1"
            ),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(
                64, (3, 3), 
                padding="same", 
                kernel_regularizer=self.l2_reg,
                name="conv2_2"
            ),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),  # 112 -> 56
            
            # ============================================================
            # BLOCK 3: Higher-level features
            # 128 filters for complex patterns
            # ============================================================
            layers.Conv2D(
                128, (3, 3), 
                padding="same", 
                kernel_regularizer=self.l2_reg,
                name="conv3_1"
            ),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(
                128, (3, 3), 
                padding="same", 
                kernel_regularizer=self.l2_reg,
                name="conv3_2"
            ),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),  # 56 -> 28
            
            # ============================================================
            # BLOCK 4: Deep features
            # 256 filters for abstract representations
            # ============================================================
            layers.Conv2D(
                256, (3, 3), 
                padding="same", 
                kernel_regularizer=self.l2_reg,
                name="conv4_1"
            ),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(
                256, (3, 3), 
                padding="same", 
                kernel_regularizer=self.l2_reg,
                name="conv4_2"
            ),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),  # 28 -> 14
            
            # ============================================================
            # CLASSIFICATION HEAD
            # Global Average Pooling reduces each feature map to single value
            # Much fewer parameters than Flatten + Dense
            # ============================================================
            layers.GlobalAveragePooling2D(),
            
            layers.Dense(256, kernel_regularizer=self.l2_reg),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(self.dropout_rate),
            
            layers.Dense(128, kernel_regularizer=self.l2_reg),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(self.dropout_rate / 2),
            
            # Output layer
            layers.Dense(
                self.output_units,
                activation=self.final_activation,
                name="output"
            )
        ])
        
        logger.info(f"Custom CNN built: {model.count_params():,} parameters")
        return model
    
    def _build_transfer_model(
        self,
        base_model_class,
        use_pretrained: bool = True,
        freeze_base: bool = True,
        model_name: str = "TransferModel"
    ) -> keras.Model:
        """
        Build a transfer learning model using pretrained weights.
        
        As per PDF - Transfer Learning Approach:
        ========================================
        Transfer learning is highly effective for medical imaging because:
        1. Pre-trained models learned useful low-level features (edges, textures)
        2. Medical datasets are often small - transfer learning prevents overfitting
        3. Fine-tuning is faster than training from scratch
        4. ImageNet features transfer well to medical images
        
        Architecture:
        - Base Model (VGG16/ResNet50/DenseNet121/EfficientNet) with ImageNet weights
        - Global Average Pooling (reduces parameters)
        - Dense layers with Dropout (regularization)
        - Output layer (sigmoid/softmax based on classification mode)
        
        Args:
            base_model_class: Keras application class
            use_pretrained: Use ImageNet weights. Default: True
            freeze_base: Freeze base model layers initially. Default: True
            model_name: Name of the model for logging
            
        Returns:
            Keras model with custom classification head
        """
        # Load base model with ImageNet pretrained weights
        weights = "imagenet" if use_pretrained else None
        base_model = base_model_class(
            weights=weights,
            include_top=False,
            input_shape=self.input_shape
        )
        
        # Freeze base model if specified (for initial training)
        if freeze_base:
            base_model.trainable = False
            logger.info(f"{model_name} base model frozen for transfer learning")
        
        # Build complete model
        inputs = keras.Input(shape=self.input_shape)
        
        # Preprocessing specific to each architecture
        if base_model_class in [EfficientNetB0, EfficientNetB3]:
            x = inputs  # EfficientNet has built-in preprocessing
        else:
            x = tf.keras.applications.imagenet_utils.preprocess_input(
                inputs, 
                mode="tf"
            )
        
        # Pass through base model
        x = base_model(x, training=False)
        
        # Custom classification head
        x = layers.GlobalAveragePooling2D(name="global_pool")(x)
        x = layers.BatchNormalization()(x)
        
        x = layers.Dense(256, kernel_regularizer=self.l2_reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        x = layers.Dense(128, kernel_regularizer=self.l2_reg)(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(self.dropout_rate / 2)(x)
        
        # Output layer based on classification mode
        outputs = layers.Dense(
            self.output_units, 
            activation=self.final_activation, 
            name="output"
        )(x)
        
        model = keras.Model(inputs, outputs, name=f"{model_name}_Medical")
        
        logger.info(f"{model_name} built: {model.count_params():,} total parameters, "
                   f"{base_model.count_params():,} base model parameters")
        
        return model
    
    def _build_attention_cnn(self) -> keras.Model:
        """
        Build a CNN with attention mechanism for better interpretability.
        
        Attention Mechanism Benefits for Medical Imaging:
        - Focuses model on diagnostically relevant regions
        - Provides visual explanations of predictions
        - Improves accuracy for localized abnormalities
        - Helps clinicians understand AI reasoning
        
        Architecture:
        - Convolutional feature extraction
        - Spatial attention module
        - Channel attention module
        - Classification head
        """
        inputs = keras.Input(shape=self.input_shape)
        
        # Initial convolution
        x = layers.Conv2D(32, (3, 3), padding="same")(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 2))(x)
        
        # Block 2
        x = layers.Conv2D(64, (3, 3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 2))(x)
        
        # Block 3
        x = layers.Conv2D(128, (3, 3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 2))(x)
        
        # Block 4
        x = layers.Conv2D(256, (3, 3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        
        # ============================================================
        # ATTENTION MECHANISM
        # Channel attention + Spatial attention
        # ============================================================
        
        # Channel Attention
        channel_avg = layers.GlobalAveragePooling2D()(x)
        channel_max = layers.GlobalMaxPooling2D()(x)
        
        channel_dense1 = layers.Dense(64, activation="relu")
        channel_dense2 = layers.Dense(256)
        
        channel_avg = channel_dense2(channel_dense1(channel_avg))
        channel_max = channel_dense2(channel_dense1(channel_max))
        
        channel_attention = layers.Activation("sigmoid")(
            layers.Add()([channel_avg, channel_max])
        )
        channel_attention = layers.Reshape((1, 1, 256))(channel_attention)
        x = layers.Multiply()([x, channel_attention])
        
        # Spatial Attention
        spatial_avg = layers.Lambda(lambda t: tf.reduce_mean(t, axis=-1, keepdims=True))(x)
        spatial_max = layers.Lambda(lambda t: tf.reduce_max(t, axis=-1, keepdims=True))(x)
        spatial_concat = layers.Concatenate()([spatial_avg, spatial_max])
        spatial_attention = layers.Conv2D(1, (7, 7), padding="same", activation="sigmoid")(spatial_concat)
        x = layers.Multiply()([x, spatial_attention])
        
        # Classification head
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(self.dropout_rate / 2)(x)
        
        if self.num_classes == 2:
            outputs = layers.Dense(1, activation="sigmoid", name="output")(x)
        else:
            outputs = layers.Dense(self.num_classes, activation="softmax", name="output")(x)
        
        model = keras.Model(inputs, outputs, name="attention_cnn")
        
        return model
    
    @staticmethod
    def unfreeze_layers(
        model: keras.Model,
        num_layers: int = -1,
        layer_names: Optional[List[str]] = None
    ) -> keras.Model:
        """
        Unfreeze layers for fine-tuning.
        
        Fine-tuning strategy:
        1. Train with frozen base (fast, prevents overfitting)
        2. Unfreeze top layers and train with lower learning rate
        
        Args:
            model: The Keras model
            num_layers: Number of layers to unfreeze from the end (-1 for all)
            layer_names: Specific layer names to unfreeze
            
        Returns:
            Model with unfrozen layers
        """
        if num_layers == -1:
            # Unfreeze all layers
            for layer in model.layers:
                layer.trainable = True
        elif layer_names:
            # Unfreeze specific layers
            for layer in model.layers:
                if layer.name in layer_names:
                    layer.trainable = True
        else:
            # Unfreeze last n layers
            for layer in model.layers[-num_layers:]:
                layer.trainable = True
                
        return model


def compile_model(
    model: keras.Model,
    learning_rate: float = 0.0001,
    num_classes: int = 2,
    class_weights: Optional[dict] = None
) -> keras.Model:
    """
    Compile the model with appropriate optimizer and loss function.
    
    Args:
        model: Keras model to compile
        learning_rate: Learning rate for optimizer
        num_classes: Number of classes
        class_weights: Optional class weights for imbalanced data
        
    Returns:
        Compiled model
    """
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    if num_classes == 2:
        loss = "binary_crossentropy"
        metrics = [
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc")
        ]
    else:
        loss = "categorical_crossentropy"
        metrics = [
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ]
    
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=metrics
    )
    
    return model


def get_model_summary(model: keras.Model) -> dict:
    """
    Get a summary of model architecture.
    
    Args:
        model: Keras model
        
    Returns:
        Dictionary with model information
    """
    trainable_params = sum([
        tf.reduce_prod(var.shape).numpy() 
        for var in model.trainable_variables
    ])
    non_trainable_params = sum([
        tf.reduce_prod(var.shape).numpy() 
        for var in model.non_trainable_variables
    ])
    
    return {
        "name": model.name,
        "total_params": trainable_params + non_trainable_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "num_layers": len(model.layers),
        "input_shape": model.input_shape,
        "output_shape": model.output_shape
    }


if __name__ == "__main__":
    print("Medical Image CNN Model Factory")
    print("=" * 50)
    
    # Create model factory
    factory = MedicalImageCNN(
        input_shape=(224, 224, 3),
        num_classes=2,
        dropout_rate=0.5
    )
    
    # List available architectures
    architectures = [
        "custom_cnn",
        "vgg16", 
        "resnet50",
        "efficientnet_b0",
        "densenet121",
        "attention_cnn"
    ]
    
    print("\nAvailable architectures:")
    for arch in architectures:
        print(f"  - {arch}")
    
    # Build and display custom CNN
    print("\n" + "=" * 50)
    print("Building Custom CNN...")
    model = factory.build_model("custom_cnn")
    model = compile_model(model, learning_rate=0.0001, num_classes=2)
    
    summary = get_model_summary(model)
    print(f"\nModel: {summary['name']}")
    print(f"Total Parameters: {summary['total_params']:,}")
    print(f"Trainable Parameters: {summary['trainable_params']:,}")
    print(f"Input Shape: {summary['input_shape']}")
    print(f"Output Shape: {summary['output_shape']}")
