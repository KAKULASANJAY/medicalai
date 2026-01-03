"""
Prediction Utilities for Medical Image Analysis
================================================

This module provides:
1. Single image prediction
2. Batch prediction
3. Prediction with confidence scores
4. Prediction explanation with Grad-CAM
"""

import os
import sys
import numpy as np
from typing import Tuple, Optional, List, Dict, Union
import tensorflow as tf
from tensorflow import keras

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import MedicalImagePreprocessor
from src.evaluate import GradCAM


class MedicalImagePredictor:
    """
    Predictor class for medical image classification.
    
    Provides easy-to-use interface for:
    - Loading trained models
    - Making predictions on new images
    - Generating confidence scores
    - Explaining predictions with Grad-CAM
    
    Example:
        >>> predictor = MedicalImagePredictor(
        ...     model_path="models/best_model.keras",
        ...     class_names=["Normal", "Pneumonia"]
        ... )
        >>> result = predictor.predict("new_xray.jpg")
        >>> print(f"Prediction: {result['class']} ({result['confidence']:.2%})")
    """
    
    def __init__(
        self,
        model_path: str,
        class_names: List[str],
        target_size: Tuple[int, int] = (224, 224),
        threshold: float = 0.5
    ):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to trained model file
            class_names: List of class names
            target_size: Input image size expected by model
            threshold: Classification threshold for binary classification
        """
        # Load model
        print(f"Loading model from: {model_path}")
        self.model = keras.models.load_model(model_path)
        print("Model loaded successfully!")
        
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.target_size = target_size
        self.threshold = threshold
        
        # Initialize preprocessor
        self.preprocessor = MedicalImagePreprocessor(
            target_size=target_size,
            normalize=True,
            color_mode="rgb",
            apply_noise_removal=True,
            apply_contrast_enhancement=True
        )
        
        # Initialize Grad-CAM (optional, for explainability)
        try:
            self.gradcam = GradCAM(self.model)
            self.explainability_available = True
        except Exception as e:
            print(f"Grad-CAM not available: {e}")
            self.explainability_available = False
    
    def predict(
        self,
        image: Union[str, np.ndarray],
        return_probabilities: bool = True,
        explain: bool = False
    ) -> Dict:
        """
        Make prediction on a single image.
        
        Args:
            image: Image path or numpy array
            return_probabilities: Include class probabilities
            explain: Generate Grad-CAM explanation
            
        Returns:
            Dictionary with prediction results
        """
        # Preprocess image
        if isinstance(image, str):
            processed_image, original_image = self.preprocessor.preprocess(
                image, return_original=True
            )
        else:
            processed_image = self.preprocessor.preprocess(image)
            original_image = image
        
        # Add batch dimension
        input_image = np.expand_dims(processed_image, axis=0)
        
        # Get predictions
        predictions = self.model.predict(input_image, verbose=0)
        
        # Process predictions
        if self.num_classes == 2:
            # Binary classification
            probability = float(predictions[0][0]) if predictions.shape[-1] == 1 else float(predictions[0][1])
            predicted_class_idx = 1 if probability > self.threshold else 0
            probabilities = [1 - probability, probability]
        else:
            # Multi-class classification
            probabilities = predictions[0].tolist()
            predicted_class_idx = int(np.argmax(predictions[0]))
            probability = float(predictions[0][predicted_class_idx])
        
        # Build result dictionary
        result = {
            "predicted_class": self.class_names[predicted_class_idx],
            "predicted_class_index": predicted_class_idx,
            "confidence": probability,
            "threshold": self.threshold
        }
        
        if return_probabilities:
            result["probabilities"] = {
                class_name: prob
                for class_name, prob in zip(self.class_names, probabilities)
            }
        
        # Generate explanation if requested
        if explain and self.explainability_available:
            heatmap = self.gradcam.generate_heatmap(
                processed_image, 
                class_idx=predicted_class_idx
            )
            result["heatmap"] = heatmap
            result["original_image"] = original_image
        
        return result
    
    def predict_batch(
        self,
        image_paths: List[str],
        show_progress: bool = True
    ) -> List[Dict]:
        """
        Make predictions on multiple images.
        
        Args:
            image_paths: List of image file paths
            show_progress: Show progress bar
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        try:
            from tqdm import tqdm
            iterator = tqdm(image_paths, desc="Predicting") if show_progress else image_paths
        except ImportError:
            iterator = image_paths
        
        for path in iterator:
            try:
                result = self.predict(path)
                result["image_path"] = path
                results.append(result)
            except Exception as e:
                results.append({
                    "image_path": path,
                    "error": str(e)
                })
        
        return results
    
    def predict_with_visualization(
        self,
        image: Union[str, np.ndarray],
        save_path: Optional[str] = None,
        show: bool = True
    ):
        """
        Make prediction and visualize with Grad-CAM.
        
        Args:
            image: Image path or numpy array
            save_path: Path to save visualization
            show: Whether to display
        """
        import matplotlib.pyplot as plt
        
        # Get prediction with explanation
        result = self.predict(image, explain=True)
        
        if "heatmap" not in result:
            print("Explainability not available")
            return result
        
        # Visualize
        self.gradcam.visualize(
            result["original_image"],
            result["heatmap"],
            save_path=save_path,
            show=show
        )
        
        # Print prediction
        print(f"\n{'='*50}")
        print(f"Prediction: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"{'='*50}")
        
        if "probabilities" in result:
            print("\nClass Probabilities:")
            for class_name, prob in result["probabilities"].items():
                bar = "█" * int(prob * 20)
                print(f"  {class_name:<15} {prob:>6.2%} {bar}")
        
        return result
    
    def get_prediction_summary(self, results: List[Dict]) -> Dict:
        """
        Generate summary statistics from batch predictions.
        
        Args:
            results: List of prediction results
            
        Returns:
            Summary statistics dictionary
        """
        successful = [r for r in results if "error" not in r]
        failed = [r for r in results if "error" in r]
        
        class_counts = {}
        confidence_sum = {}
        
        for result in successful:
            class_name = result["predicted_class"]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            confidence_sum[class_name] = confidence_sum.get(class_name, 0) + result["confidence"]
        
        avg_confidence = {
            class_name: confidence_sum[class_name] / class_counts[class_name]
            for class_name in class_counts
        }
        
        return {
            "total_images": len(results),
            "successful": len(successful),
            "failed": len(failed),
            "class_distribution": class_counts,
            "average_confidence": avg_confidence,
            "failed_images": [r["image_path"] for r in failed]
        }


def load_and_predict(
    model_path: str,
    image_path: str,
    class_names: List[str]
) -> Dict:
    """
    Convenience function for quick predictions.
    
    Args:
        model_path: Path to trained model
        image_path: Path to image
        class_names: List of class names
        
    Returns:
        Prediction result dictionary
    """
    predictor = MedicalImagePredictor(model_path, class_names)
    return predictor.predict(image_path)


if __name__ == "__main__":
    print("Medical Image Predictor")
    print("=" * 50)
    print("\nThis module provides:")
    print("  1. Single image prediction")
    print("  2. Batch prediction")
    print("  3. Prediction with Grad-CAM visualization")
    print("  4. Confidence score analysis")
    
    print("\nExample usage:")
    print("""
    from src.predict import MedicalImagePredictor
    
    # Initialize predictor
    predictor = MedicalImagePredictor(
        model_path="models/best_model.keras",
        class_names=["Normal", "Pneumonia"]
    )
    
    # Single prediction
    result = predictor.predict("xray_image.jpg")
    print(f"Prediction: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.2%}")
    
    # Prediction with visualization
    predictor.predict_with_visualization("xray_image.jpg")
    
    # Batch prediction
    results = predictor.predict_batch(["img1.jpg", "img2.jpg", "img3.jpg"])
    summary = predictor.get_prediction_summary(results)
    """)
