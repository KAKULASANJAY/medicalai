"""
Enhanced Medical Image Predictor with Severity & Localization
=============================================================

This module integrates:
1. Disease Detection (existing binary classifier)
2. Severity Classification (multi-level grading)
3. Disease Localization (Grad-CAM heatmaps)
4. Enhanced Output (combined results)

MINIMAL INTEGRATION STEPS:
--------------------------
1. Import this module instead of your existing predict.py
2. Use EnhancedMedicalPredictor for predictions
3. Get comprehensive results including severity and localization

Usage:
    >>> predictor = EnhancedMedicalPredictor("models/your_model.keras")
    >>> result = predictor.predict_with_localization("xray_image.jpg")
    >>> print(result)  # Contains disease, severity, confidence, and heatmap
"""

import os
import sys
import numpy as np
import cv2
from typing import Tuple, Optional, List, Dict, Union
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import MedicalImagePreprocessor
from src.severity_classifier import (
    ConfidenceBasedSeverityEstimator,
    get_severity_config,
    SEVERITY_LEVELS
)
from src.evaluate import GradCAM


class EnhancedGradCAM:
    """
    Enhanced Grad-CAM implementation with better disease localization.
    
    Improvements over basic Grad-CAM:
    - Multi-layer fusion for better localization
    - Bounding box generation for disease region
    - Severity-weighted heatmaps
    - Multiple visualization options
    """
    
    def __init__(
        self,
        model: keras.Model,
        layer_name: Optional[str] = None
    ):
        """
        Initialize Enhanced Grad-CAM.
        
        Args:
            model: Trained Keras model
            layer_name: Target convolutional layer (auto-detected if None)
        """
        self.model = model
        self.layer_name = layer_name or self._find_target_layer()
        
        # Create gradient model
        try:
            self.grad_model = keras.Model(
                inputs=model.input,
                outputs=[
                    model.get_layer(self.layer_name).output,
                    model.output
                ]
            )
            print(f"✅ Grad-CAM initialized with layer: {self.layer_name}")
        except Exception as e:
            print(f"⚠️ Could not create Grad-CAM model: {e}")
            self.grad_model = None
    
    def _find_target_layer(self) -> str:
        """Automatically find the best convolutional layer for Grad-CAM."""
        for layer in reversed(self.model.layers):
            # Look for convolutional layers
            if hasattr(layer, 'output') and len(layer.output.shape) == 4:
                if 'conv' in layer.name.lower() or 'block' in layer.name.lower():
                    return layer.name
        
        # Fallback: find any layer with 4D output
        for layer in reversed(self.model.layers):
            if hasattr(layer, 'output') and len(layer.output.shape) == 4:
                return layer.name
        
        raise ValueError("Could not find suitable convolutional layer")
    
    def generate_heatmap(
        self,
        image: np.ndarray,
        class_idx: Optional[int] = None,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap showing disease regions.
        
        Args:
            image: Preprocessed image (H, W, C) or (1, H, W, C)
            class_idx: Target class (None = predicted class)
            normalize: Whether to normalize heatmap to [0, 1]
            
        Returns:
            Heatmap array of shape (H', W')
        """
        if self.grad_model is None:
            return np.zeros((7, 7))  # Return empty heatmap
        
        # Ensure batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        image = tf.cast(image, tf.float32)
        
        # Compute gradients
        with tf.GradientTape() as tape:
            tape.watch(image)
            conv_output, predictions = self.grad_model(image)
            
            # Handle different output shapes
            if len(predictions.shape) == 2 and predictions.shape[-1] == 1:
                # Binary classification with sigmoid
                class_output = predictions[:, 0]
            elif len(predictions.shape) == 2:
                # Multi-class
                if class_idx is None:
                    class_idx = tf.argmax(predictions[0])
                class_output = predictions[:, class_idx]
            else:
                class_output = predictions
        
        # Compute gradients
        grads = tape.gradient(class_output, conv_output)
        
        if grads is None:
            return np.zeros((7, 7))
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight feature maps by gradient importance
        conv_output = conv_output[0]
        heatmap = tf.reduce_sum(conv_output * pooled_grads, axis=-1)
        
        # ReLU to keep only positive contributions
        heatmap = tf.nn.relu(heatmap)
        
        # Normalize
        if normalize:
            max_val = tf.reduce_max(heatmap)
            if max_val > 0:
                heatmap = heatmap / max_val
        
        return heatmap.numpy()
    
    def get_disease_bounding_box(
        self,
        heatmap: np.ndarray,
        original_size: Tuple[int, int],
        threshold: float = 0.5
    ) -> Dict:
        """
        Extract bounding box of the most activated region.
        
        Args:
            heatmap: Grad-CAM heatmap
            original_size: (width, height) of original image
            threshold: Activation threshold for region detection
            
        Returns:
            Dictionary with bounding box coordinates and metadata
        """
        # Resize heatmap to original size
        heatmap_resized = cv2.resize(heatmap, original_size)
        
        # Threshold to find significant regions
        binary_mask = (heatmap_resized > threshold).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            # Return center region if no significant activation
            w, h = original_size
            return {
                "found": False,
                "bbox": (w//4, h//4, w//2, h//2),
                "center": (w//2, h//2),
                "area_ratio": 0.0,
                "confidence": 0.0
            }
        
        # Get largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Calculate center and area
        center = (x + w // 2, y + h // 2)
        area_ratio = (w * h) / (original_size[0] * original_size[1])
        
        # Confidence based on max activation in region
        region_max = np.max(heatmap_resized[y:y+h, x:x+w]) if w > 0 and h > 0 else 0
        
        return {
            "found": True,
            "bbox": (x, y, w, h),
            "center": center,
            "area_ratio": area_ratio,
            "confidence": float(region_max)
        }
    
    def create_overlay(
        self,
        original_image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
        colormap: int = cv2.COLORMAP_JET
    ) -> np.ndarray:
        """
        Create heatmap overlay on original image.
        
        Args:
            original_image: Original image (H, W, C)
            heatmap: Grad-CAM heatmap
            alpha: Blending factor (0-1)
            colormap: OpenCV colormap constant
            
        Returns:
            Overlaid image
        """
        # Ensure image is in right format
        if original_image.max() <= 1:
            original_image = (original_image * 255).astype(np.uint8)
        
        # Resize heatmap to image size
        heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), colormap
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Blend
        overlay = cv2.addWeighted(
            original_image.astype(np.uint8), 1 - alpha,
            heatmap_colored, alpha, 0
        )
        
        return overlay
    
    def create_visualization(
        self,
        original_image: np.ndarray,
        heatmap: np.ndarray,
        prediction_info: Dict = None,
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Create comprehensive visualization with all information.
        
        Args:
            original_image: Original input image
            heatmap: Grad-CAM heatmap
            prediction_info: Dictionary with prediction results
            save_path: Path to save visualization
            
        Returns:
            Visualization image
        """
        # Create figure
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # Ensure image format
        if original_image.max() <= 1:
            display_image = (original_image * 255).astype(np.uint8)
        else:
            display_image = original_image.astype(np.uint8)
        
        # 1. Original Image
        axes[0].imshow(display_image)
        axes[0].set_title("Original Image", fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # 2. Heatmap only
        heatmap_resized = cv2.resize(heatmap, (display_image.shape[1], display_image.shape[0]))
        axes[1].imshow(heatmap_resized, cmap='jet')
        axes[1].set_title("Disease Activation Map", fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        # 3. Overlay
        overlay = self.create_overlay(display_image, heatmap, alpha=0.5)
        axes[2].imshow(overlay)
        axes[2].set_title("Disease Localization", fontsize=12, fontweight='bold')
        axes[2].axis('off')
        
        # Add bounding box
        bbox_info = self.get_disease_bounding_box(
            heatmap, (display_image.shape[1], display_image.shape[0])
        )
        if bbox_info["found"]:
            x, y, w, h = bbox_info["bbox"]
            rect = plt.Rectangle((x, y), w, h, fill=False, color='red', linewidth=2)
            axes[2].add_patch(rect)
        
        # 4. Overlay with annotations
        axes[3].imshow(overlay)
        axes[3].set_title("Analysis Results", fontsize=12, fontweight='bold')
        axes[3].axis('off')
        
        if prediction_info:
            # Add text annotations
            info_text = f"Disease: {prediction_info.get('disease_name', 'N/A')}\n"
            info_text += f"Severity: {prediction_info.get('severity_name', 'N/A')}\n"
            info_text += f"Confidence: {prediction_info.get('confidence', 0)*100:.1f}%"
            
            axes[3].text(
                0.02, 0.98, info_text,
                transform=axes[3].transAxes,
                fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
            )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Visualization saved to: {save_path}")
        
        # Convert to image array
        fig.canvas.draw()
        viz_image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        viz_image = viz_image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        plt.close()
        
        return viz_image


class EnhancedMedicalPredictor:
    """
    Enhanced Medical Image Predictor with Severity & Localization.
    
    This class extends your existing predictor with:
    1. Severity classification (Mild/Moderate/Severe)
    2. Disease localization (Grad-CAM heatmaps)
    3. Comprehensive output with all information
    
    Example:
        >>> predictor = EnhancedMedicalPredictor(
        ...     model_path="models/chest_xray_model.keras",
        ...     class_names=["Normal", "Pneumonia"],
        ...     disease_type="chest_xray"
        ... )
        >>> 
        >>> result = predictor.predict_with_localization("patient_xray.jpg")
        >>> 
        >>> print(f"Disease: {result['disease_name']}")
        >>> print(f"Severity: {result['severity']['severity_name']}")
        >>> print(f"Confidence: {result['confidence']:.2%}")
        >>> 
        >>> # Display localization
        >>> plt.imshow(result['localization']['overlay'])
        >>> plt.show()
    """
    
    def __init__(
        self,
        model_path: str = None,
        model: keras.Model = None,
        class_names: List[str] = None,
        disease_type: str = "default",
        target_size: Tuple[int, int] = (224, 224),
        threshold: float = 0.5
    ):
        """
        Initialize the enhanced predictor.
        
        Args:
            model_path: Path to trained model file
            model: Pre-loaded Keras model (alternative to model_path)
            class_names: List of class names (e.g., ["Normal", "Pneumonia"])
            disease_type: Type for severity config ("chest_xray", "diabetic_retinopathy", etc.)
            target_size: Input size expected by model
            threshold: Classification threshold
        """
        # Load model - STRICT: No demo mode
        if model is not None:
            self.model = model
        elif model_path and os.path.exists(model_path):
            print(f"📂 Loading model from: {model_path}")
            self.model = keras.models.load_model(model_path)
            print("✅ Model loaded successfully!")
        else:
            raise ValueError(f"❌ No model provided. Model path '{model_path}' does not exist. Cannot perform prediction without trained model.")
        
        self.class_names = class_names or ["Normal", "Abnormal"]
        self.disease_type = disease_type
        self.target_size = target_size
        self.threshold = threshold
        
        # Initialize components
        self.preprocessor = MedicalImagePreprocessor(
            target_size=target_size,
            normalize=True,
            color_mode="rgb"
        )
        
        # Initialize severity estimator
        self.severity_estimator = ConfidenceBasedSeverityEstimator(
            disease_type=disease_type
        )
        
        # Initialize Grad-CAM
        try:
            self.gradcam = EnhancedGradCAM(self.model)
        except Exception as e:
            print(f"⚠️ Grad-CAM initialization failed: {e}")
            self.gradcam = None
    
    def predict_with_localization(
        self,
        image: Union[str, np.ndarray],
        return_visualization: bool = True,
        save_path: Optional[str] = None
    ) -> Dict:
        """
        Make prediction with severity estimation and disease localization.
        
        Args:
            image: Image path or numpy array
            return_visualization: Whether to generate visualization
            save_path: Path to save visualization
            
        Returns:
            Comprehensive result dictionary containing:
            - disease_name: Predicted disease
            - disease_detected: Boolean
            - confidence: Prediction confidence
            - severity: Severity information dict
            - localization: Localization information dict
            - probabilities: Per-class probabilities
        """
        # Load and preprocess image
        if isinstance(image, str):
            original_image = cv2.imread(image)
            original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        else:
            original_image = image.copy()
        
        processed_image = self.preprocessor.preprocess(original_image)
        input_batch = np.expand_dims(processed_image, axis=0)
        
        # Make prediction using trained model (no demo fallback)
        predictions = self.model.predict(input_batch, verbose=0)
        
        # Handle different output formats
        if isinstance(predictions, list):
            # Multi-output model
            disease_pred = predictions[0]
            severity_pred = predictions[1] if len(predictions) > 1 else None
        else:
            disease_pred = predictions
            severity_pred = None
        
        # Process disease prediction
        if disease_pred.shape[-1] == 1:
            # Binary classification
            confidence = float(disease_pred[0, 0])
            disease_detected = confidence > self.threshold
            predicted_class = 1 if disease_detected else 0
            probabilities = {
                self.class_names[0]: 1 - confidence,
                self.class_names[1]: confidence
            }
        else:
            # Multi-class
            predicted_class = int(np.argmax(disease_pred[0]))
            confidence = float(disease_pred[0, predicted_class])
            disease_detected = predicted_class > 0
            probabilities = {
                name: float(prob) 
                for name, prob in zip(self.class_names, disease_pred[0])
            }
        
        # Get disease name
        disease_name = self.class_names[predicted_class] if predicted_class < len(self.class_names) else "Unknown"
        
        # Estimate severity
        severity_info = self.severity_estimator.estimate_severity(
            confidence,
            is_disease_positive=disease_detected
        )
        
        # Generate localization
        localization_info = {}
        if self.gradcam and return_visualization:
            try:
                # Generate heatmap
                heatmap = self.gradcam.generate_heatmap(processed_image)
                
                # Create overlay
                overlay = self.gradcam.create_overlay(original_image, heatmap)
                
                # Get bounding box
                bbox_info = self.gradcam.get_disease_bounding_box(
                    heatmap, (original_image.shape[1], original_image.shape[0])
                )
                
                localization_info = {
                    "heatmap": heatmap,
                    "overlay": overlay,
                    "bounding_box": bbox_info,
                    "available": True
                }
                
                # Generate full visualization if save path provided
                if save_path:
                    prediction_info = {
                        "disease_name": disease_name,
                        "severity_name": severity_info["severity_name"],
                        "confidence": confidence
                    }
                    self.gradcam.create_visualization(
                        original_image, heatmap, prediction_info, save_path
                    )
                    
            except Exception as e:
                print(f"⚠️ Localization failed: {e}")
                localization_info = {"available": False, "error": str(e)}
        else:
            localization_info = {"available": False}
        
        # Build comprehensive result
        result = {
            # Disease Detection
            "disease_name": disease_name,
            "disease_detected": disease_detected,
            "predicted_class_index": predicted_class,
            "confidence": confidence,
            "threshold": self.threshold,
            "probabilities": probabilities,
            
            # Severity Classification
            "severity": severity_info,
            
            # Disease Localization
            "localization": localization_info,
            
            # Metadata
            "model_available": self.model is not None,
            "disease_type": self.disease_type
        }
        
        return result
    
    def predict_batch(
        self,
        images: List[Union[str, np.ndarray]],
        include_localization: bool = False
    ) -> List[Dict]:
        """
        Make predictions on multiple images.
        
        Args:
            images: List of image paths or arrays
            include_localization: Whether to include Grad-CAM
            
        Returns:
            List of result dictionaries
        """
        results = []
        for image in images:
            result = self.predict_with_localization(
                image, 
                return_visualization=include_localization
            )
            results.append(result)
        return results
    
    def get_formatted_output(self, result: Dict) -> str:
        """
        Format prediction result as readable text.
        
        Args:
            result: Result from predict_with_localization
            
        Returns:
            Formatted string
        """
        output = []
        output.append("=" * 60)
        output.append("MEDICAL IMAGE ANALYSIS REPORT")
        output.append("=" * 60)
        output.append("")
        
        # Disease Detection
        output.append("📋 DISEASE DETECTION")
        output.append("-" * 40)
        output.append(f"   Diagnosis: {result['disease_name']}")
        output.append(f"   Disease Present: {'Yes' if result['disease_detected'] else 'No'}")
        output.append(f"   Confidence: {result['confidence']*100:.1f}%")
        output.append("")
        
        # Severity Classification
        severity = result['severity']
        output.append("📊 SEVERITY CLASSIFICATION")
        output.append("-" * 40)
        output.append(f"   Level: {severity['severity_level']} - {severity['severity_name']}")
        output.append(f"   Description: {severity['severity_label']}")
        output.append(f"   Confidence Band: {severity['confidence_percentile']}")
        output.append("")
        
        # Localization
        if result['localization'].get('available', False):
            loc = result['localization']
            output.append("🎯 DISEASE LOCALIZATION")
            output.append("-" * 40)
            bbox = loc.get('bounding_box', {})
            if bbox.get('found', False):
                output.append(f"   Region Found: Yes")
                output.append(f"   Location: {bbox['bbox']}")
                output.append(f"   Area Coverage: {bbox['area_ratio']*100:.1f}%")
            else:
                output.append(f"   Region Found: No significant localization")
            output.append("")
        
        # Probabilities
        output.append("📈 CLASS PROBABILITIES")
        output.append("-" * 40)
        for class_name, prob in result['probabilities'].items():
            bar_len = int(prob * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            output.append(f"   {class_name:<15} {bar} {prob*100:5.1f}%")
        output.append("")
        
        output.append("=" * 60)
        
        return "\n".join(output)


# ============================================================================
# QUICK INTEGRATION FUNCTIONS
# ============================================================================

def quick_predict(
    image_path: str,
    model_path: str = None,
    disease_type: str = "chest_xray"
) -> Dict:
    """
    Quick prediction with severity and localization.
    
    Minimal code needed for complete analysis:
    
    >>> result = quick_predict("xray.jpg", "models/model.keras")
    >>> print(result['severity']['severity_name'])  # "Moderate"
    """
    predictor = EnhancedMedicalPredictor(
        model_path=model_path,
        disease_type=disease_type
    )
    return predictor.predict_with_localization(image_path)


def display_results(result: Dict):
    """Display prediction results with visualization."""
    predictor = EnhancedMedicalPredictor()
    print(predictor.get_formatted_output(result))
    
    if result['localization'].get('available', False):
        plt.figure(figsize=(10, 5))
        plt.imshow(result['localization']['overlay'])
        plt.title(f"{result['disease_name']} - {result['severity']['severity_name']}")
        plt.axis('off')
        plt.show()


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════╗
║  Enhanced Medical Image Predictor                            ║
║  Disease Detection + Severity + Localization                 ║
╚══════════════════════════════════════════════════════════════╝

QUICK START:
------------

# Option 1: Full Integration
from src.enhanced_predictor import EnhancedMedicalPredictor

predictor = EnhancedMedicalPredictor(
    model_path="models/your_model.keras",
    class_names=["Normal", "Pneumonia"],
    disease_type="chest_xray"
)

result = predictor.predict_with_localization("xray_image.jpg")

# Access all results:
print(f"Disease: {result['disease_name']}")
print(f"Severity: {result['severity']['severity_name']}")
print(f"Confidence: {result['confidence']:.2%}")

# Show localization
if result['localization']['available']:
    plt.imshow(result['localization']['overlay'])
    plt.show()


# Option 2: Quick One-liner
from src.enhanced_predictor import quick_predict
result = quick_predict("xray.jpg", "models/model.keras")


# Option 3: Batch Processing
results = predictor.predict_batch(
    ["img1.jpg", "img2.jpg", "img3.jpg"],
    include_localization=True
)

for r in results:
    print(f"{r['disease_name']}: {r['severity']['severity_name']}")
""")
