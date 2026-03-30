"""
Disease Severity Classification Module
======================================

Extends existing binary classification to multi-level severity grading.

Severity Levels:
- Level 0: Normal / No Disease
- Level 1: Mild 
- Level 2: Moderate
- Level 3: Severe
- Level 4: Critical (for some diseases)

This module provides:
1. Severity classification head for existing models
2. Multi-output model (disease + severity)
3. Confidence-based severity estimation
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple, List, Dict, Optional, Union
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# SEVERITY LEVEL DEFINITIONS
# ============================================================================

SEVERITY_LEVELS = {
    "chest_xray": {
        0: {"name": "Normal", "label": "No Disease", "color": "#22c55e"},
        1: {"name": "Mild", "label": "Early Stage / Minor Finding", "color": "#eab308"},
        2: {"name": "Moderate", "label": "Established Disease", "color": "#f97316"},
        3: {"name": "Severe", "label": "Advanced Disease", "color": "#ef4444"},
        4: {"name": "Critical", "label": "Life-Threatening", "color": "#7f1d1d"}
    },
    "diabetic_retinopathy": {
        0: {"name": "No DR", "label": "No Diabetic Retinopathy", "color": "#22c55e"},
        1: {"name": "Mild NPDR", "label": "Mild Non-Proliferative DR", "color": "#eab308"},
        2: {"name": "Moderate NPDR", "label": "Moderate Non-Proliferative DR", "color": "#f97316"},
        3: {"name": "Severe NPDR", "label": "Severe Non-Proliferative DR", "color": "#ef4444"},
        4: {"name": "PDR", "label": "Proliferative Diabetic Retinopathy", "color": "#7f1d1d"}
    },
    "brain_tumor": {
        0: {"name": "Normal", "label": "No Tumor Detected", "color": "#22c55e"},
        1: {"name": "Grade I", "label": "Low-Grade / Benign", "color": "#eab308"},
        2: {"name": "Grade II", "label": "Low-Grade / Slow Growing", "color": "#f97316"},
        3: {"name": "Grade III", "label": "High-Grade / Anaplastic", "color": "#ef4444"},
        4: {"name": "Grade IV", "label": "High-Grade / Glioblastoma", "color": "#7f1d1d"}
    },
    "skin_cancer": {
        0: {"name": "Benign", "label": "Non-Cancerous Lesion", "color": "#22c55e"},
        1: {"name": "Atypical", "label": "Atypical / Monitor", "color": "#eab308"},
        2: {"name": "In Situ", "label": "Cancer In Situ (Stage 0)", "color": "#f97316"},
        3: {"name": "Invasive", "label": "Invasive Cancer", "color": "#ef4444"},
        4: {"name": "Metastatic", "label": "Metastatic Cancer", "color": "#7f1d1d"}
    },
    "default": {
        0: {"name": "Normal", "label": "No Abnormality", "color": "#22c55e"},
        1: {"name": "Mild", "label": "Mild Severity", "color": "#eab308"},
        2: {"name": "Moderate", "label": "Moderate Severity", "color": "#f97316"},
        3: {"name": "Severe", "label": "Severe", "color": "#ef4444"}
    }
}


def get_severity_config(disease_type: str = "default") -> Dict:
    """Get severity configuration for a disease type."""
    return SEVERITY_LEVELS.get(disease_type.lower().replace(" ", "_"), SEVERITY_LEVELS["default"])


# ============================================================================
# MODEL MODIFICATIONS FOR SEVERITY CLASSIFICATION
# ============================================================================

class SeverityClassificationHead(layers.Layer):
    """
    Custom classification head that outputs both disease detection and severity.
    
    This replaces your existing final Dense layer to provide:
    1. Disease presence probability
    2. Severity level classification
    """
    
    def __init__(
        self,
        num_severity_levels: int = 4,
        dropout_rate: float = 0.5,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.num_severity_levels = num_severity_levels
        self.dropout_rate = dropout_rate
        
        # Shared feature extraction
        self.shared_dense = layers.Dense(256, activation='relu', name='severity_shared')
        self.dropout = layers.Dropout(dropout_rate)
        
        # Disease detection branch (binary)
        self.disease_dense = layers.Dense(64, activation='relu', name='disease_features')
        self.disease_output = layers.Dense(1, activation='sigmoid', name='disease_presence')
        
        # Severity classification branch (multi-class)
        self.severity_dense = layers.Dense(128, activation='relu', name='severity_features')
        self.severity_output = layers.Dense(num_severity_levels, activation='softmax', name='severity_level')
    
    def call(self, inputs, training=False):
        # Shared features
        x = self.shared_dense(inputs)
        x = self.dropout(x, training=training)
        
        # Disease presence
        disease_features = self.disease_dense(x)
        disease_prob = self.disease_output(disease_features)
        
        # Severity level
        severity_features = self.severity_dense(x)
        severity_probs = self.severity_output(severity_features)
        
        return disease_prob, severity_probs
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "num_severity_levels": self.num_severity_levels,
            "dropout_rate": self.dropout_rate
        })
        return config


def add_severity_head_to_model(
    base_model: keras.Model,
    num_severity_levels: int = 4,
    freeze_base: bool = True
) -> keras.Model:
    """
    Add severity classification head to an existing trained model.
    
    This function takes your existing binary classifier and adds
    a multi-output head for severity prediction.
    
    Args:
        base_model: Your existing trained model
        num_severity_levels: Number of severity levels (default: 4)
        freeze_base: Whether to freeze base model weights
        
    Returns:
        New model with dual outputs (disease, severity)
        
    Example:
        >>> # Load your existing model
        >>> existing_model = keras.models.load_model("models/chest_xray_model.keras")
        >>> 
        >>> # Add severity classification
        >>> severity_model = add_severity_head_to_model(existing_model, num_severity_levels=4)
        >>> 
        >>> # Fine-tune on severity-labeled data
        >>> severity_model.compile(
        ...     optimizer=keras.optimizers.Adam(1e-5),
        ...     loss={'disease_output': 'binary_crossentropy', 'severity_output': 'categorical_crossentropy'},
        ...     loss_weights={'disease_output': 0.3, 'severity_output': 0.7}
        ... )
    """
    # Freeze base model if requested
    if freeze_base:
        for layer in base_model.layers[:-1]:  # Keep all but last layer
            layer.trainable = False
    
    # Get features before the final classification layer
    # Find the last layer before Dense output
    feature_layer = None
    for layer in reversed(base_model.layers):
        if isinstance(layer, (layers.GlobalAveragePooling2D, layers.Flatten, layers.Dense)):
            if layer.output.shape[-1] > 10:  # Feature layer, not output
                feature_layer = layer
                break
    
    if feature_layer is None:
        # Use second to last layer
        feature_layer = base_model.layers[-2]
    
    # Get features
    features = feature_layer.output
    
    # Add severity classification head
    severity_head = SeverityClassificationHead(
        num_severity_levels=num_severity_levels,
        name='severity_head'
    )
    
    disease_output, severity_output = severity_head(features)
    
    # Create new model
    new_model = keras.Model(
        inputs=base_model.input,
        outputs={
            'disease_output': disease_output,
            'severity_output': severity_output
        }
    )
    
    logger.info(f"Created severity model with {num_severity_levels} severity levels")
    return new_model


def build_severity_model(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    base_architecture: str = "resnet50",
    num_severity_levels: int = 4,
    use_pretrained: bool = True
) -> keras.Model:
    """
    Build a new model with built-in severity classification.
    
    Use this if you want to train from scratch with severity labels.
    
    Args:
        input_shape: Input image dimensions
        base_architecture: Base CNN architecture
        num_severity_levels: Number of severity levels
        use_pretrained: Use ImageNet weights
        
    Returns:
        Keras model with dual outputs
    """
    from tensorflow.keras.applications import ResNet50, EfficientNetB0, DenseNet121
    
    # Select base model
    weights = 'imagenet' if use_pretrained else None
    
    if base_architecture.lower() == 'resnet50':
        base = ResNet50(weights=weights, include_top=False, input_shape=input_shape)
    elif base_architecture.lower() == 'efficientnet_b0':
        base = EfficientNetB0(weights=weights, include_top=False, input_shape=input_shape)
    elif base_architecture.lower() == 'densenet121':
        base = DenseNet121(weights=weights, include_top=False, input_shape=input_shape)
    else:
        raise ValueError(f"Unknown architecture: {base_architecture}")
    
    # Build model
    inputs = keras.Input(shape=input_shape)
    x = base(inputs)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    
    # Dual-head classification
    # Disease presence branch
    disease_branch = layers.Dense(128, activation='relu')(x)
    disease_branch = layers.Dropout(0.3)(disease_branch)
    disease_output = layers.Dense(1, activation='sigmoid', name='disease_output')(disease_branch)
    
    # Severity classification branch
    severity_branch = layers.Dense(256, activation='relu')(x)
    severity_branch = layers.Dropout(0.3)(severity_branch)
    severity_output = layers.Dense(num_severity_levels, activation='softmax', name='severity_output')(severity_branch)
    
    model = keras.Model(inputs=inputs, outputs=[disease_output, severity_output])
    
    return model


# ============================================================================
# CONFIDENCE-BASED SEVERITY ESTIMATION (NO RETRAINING)
# ============================================================================

class ConfidenceBasedSeverityEstimator:
    """
    Estimate severity from existing binary classifier output without retraining.
    
    This uses the confidence score from your existing model to estimate
    severity levels. Useful when you don't have severity-labeled data.
    
    The logic:
    - Low confidence (0.5-0.6): Mild
    - Medium confidence (0.6-0.8): Moderate  
    - High confidence (0.8-0.95): Severe
    - Very high confidence (>0.95): Critical
    """
    
    def __init__(
        self,
        thresholds: List[float] = None,
        disease_type: str = "default"
    ):
        """
        Initialize the estimator.
        
        Args:
            thresholds: Custom thresholds for severity levels
                        [normal_max, mild_max, moderate_max, severe_max]
            disease_type: Type of disease for severity labels
        """
        self.thresholds = thresholds or [0.35, 0.55, 0.75, 0.90]
        self.disease_type = disease_type
        self.severity_config = get_severity_config(disease_type)
    
    def estimate_severity(
        self,
        disease_confidence: float,
        is_disease_positive: bool = None
    ) -> Dict:
        """
        Estimate severity from disease confidence score.
        
        Args:
            disease_confidence: Model's confidence score (0-1)
            is_disease_positive: Override for disease detection
            
        Returns:
            Dictionary with severity information
        """
        # Determine if disease is present
        if is_disease_positive is None:
            is_disease_positive = disease_confidence > self.thresholds[0]
        
        if not is_disease_positive:
            severity_level = 0
        elif disease_confidence < self.thresholds[1]:
            severity_level = 1
        elif disease_confidence < self.thresholds[2]:
            severity_level = 2
        elif disease_confidence < self.thresholds[3]:
            severity_level = 3
        else:
            severity_level = min(4, len(self.severity_config) - 1)
        
        severity_info = self.severity_config.get(severity_level, self.severity_config[0])
        
        return {
            "severity_level": severity_level,
            "severity_name": severity_info["name"],
            "severity_label": severity_info["label"],
            "severity_color": severity_info["color"],
            "disease_confidence": disease_confidence,
            "is_disease_positive": is_disease_positive,
            "confidence_percentile": self._get_confidence_percentile(disease_confidence)
        }
    
    def _get_confidence_percentile(self, confidence: float) -> str:
        """Get human-readable confidence description."""
        if confidence < 0.3:
            return "Very Low"
        elif confidence < 0.5:
            return "Low"
        elif confidence < 0.7:
            return "Moderate"
        elif confidence < 0.85:
            return "High"
        else:
            return "Very High"


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def prepare_severity_labels(
    binary_labels: np.ndarray,
    confidence_scores: np.ndarray,
    num_levels: int = 4
) -> np.ndarray:
    """
    Convert binary labels + confidence to severity labels.
    
    Useful for creating pseudo-labels from existing predictions.
    
    Args:
        binary_labels: Binary disease labels (0 or 1)
        confidence_scores: Model confidence scores
        num_levels: Number of severity levels
        
    Returns:
        Severity labels (0 to num_levels-1)
    """
    severity_labels = np.zeros_like(binary_labels)
    
    # For positive cases, assign severity based on confidence
    positive_mask = binary_labels == 1
    
    if num_levels == 4:
        thresholds = [0.0, 0.33, 0.66, 1.0]
    else:
        thresholds = np.linspace(0, 1, num_levels + 1)
    
    for i in range(len(confidence_scores)):
        if positive_mask[i]:
            conf = confidence_scores[i]
            for level in range(1, num_levels):
                if conf <= thresholds[level]:
                    severity_labels[i] = level
                    break
            else:
                severity_labels[i] = num_levels - 1
    
    return severity_labels


def compile_severity_model(
    model: keras.Model,
    learning_rate: float = 0.0001,
    disease_weight: float = 0.3,
    severity_weight: float = 0.7
) -> keras.Model:
    """
    Compile a dual-output severity model.
    
    Args:
        model: Model with disease_output and severity_output
        learning_rate: Learning rate
        disease_weight: Loss weight for disease detection
        severity_weight: Loss weight for severity classification
        
    Returns:
        Compiled model
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss={
            'disease_output': 'binary_crossentropy',
            'severity_output': 'categorical_crossentropy'
        },
        loss_weights={
            'disease_output': disease_weight,
            'severity_output': severity_weight
        },
        metrics={
            'disease_output': ['accuracy', 'AUC'],
            'severity_output': ['accuracy']
        }
    )
    
    return model


# ============================================================================
# DATASET LABELING GUIDE
# ============================================================================

LABELING_GUIDE = """
================================================================================
DATASET LABELING FOR SEVERITY CLASSIFICATION
================================================================================

To train a severity classifier, you need to relabel your existing dataset
with severity levels. Here's how to organize your data:

OPTION 1: Directory Structure (Recommended)
-------------------------------------------
data/
├── train/
│   ├── 0_normal/
│   │   ├── image1.jpg
│   │   └── ...
│   ├── 1_mild/
│   │   └── ...
│   ├── 2_moderate/
│   │   └── ...
│   └── 3_severe/
│       └── ...
├── val/
│   └── (same structure)
└── test/
    └── (same structure)

OPTION 2: CSV Annotations
-------------------------
Create a CSV file with columns:
- image_path: Path to image
- disease_present: 0 or 1
- severity_level: 0, 1, 2, 3 (or more)

Example:
image_path,disease_present,severity_level
images/xray_001.jpg,1,2
images/xray_002.jpg,0,0
images/xray_003.jpg,1,3

OPTION 3: Use Confidence-Based Pseudo-Labels
--------------------------------------------
If you have a trained binary classifier, you can generate pseudo-labels:

from src.severity_classifier import prepare_severity_labels

# Get predictions from your existing model
predictions = model.predict(images)
binary_labels = (predictions > 0.5).astype(int)

# Generate severity pseudo-labels
severity_labels = prepare_severity_labels(
    binary_labels=binary_labels,
    confidence_scores=predictions,
    num_levels=4
)

LABELING CRITERIA (Medical Guidelines)
--------------------------------------

For Chest X-Ray / Pneumonia:
- Normal (0): No opacity, clear lung fields
- Mild (1): Subtle opacity, <25% lung involvement
- Moderate (2): Clear opacity, 25-50% involvement
- Severe (3): Extensive opacity, >50% involvement

For Diabetic Retinopathy:
- No DR (0): No visible retinopathy
- Mild NPDR (1): Microaneurysms only
- Moderate NPDR (2): More than microaneurysms
- Severe NPDR (3): Extensive retinal hemorrhages
- PDR (4): Neovascularization or vitreous hemorrhage

For Brain Tumor:
- Normal (0): No mass or lesion
- Grade I (1): Slow growing, well-defined borders
- Grade II (2): Slow growing, infiltrative
- Grade III (3): Anaplastic, rapidly growing
- Grade IV (4): Most aggressive (glioblastoma)

================================================================================
"""

def print_labeling_guide():
    """Print the dataset labeling guide."""
    print(LABELING_GUIDE)


if __name__ == "__main__":
    print("Severity Classification Module")
    print("=" * 50)
    print("\nThis module provides:")
    print("  1. SeverityClassificationHead - Custom layer for dual-output")
    print("  2. add_severity_head_to_model() - Extend existing models")
    print("  3. build_severity_model() - Build new severity-aware models")
    print("  4. ConfidenceBasedSeverityEstimator - No retraining needed")
    print("\nRun print_labeling_guide() for dataset preparation help")
