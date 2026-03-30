"""
Model Evaluation and Metrics for Medical Image Analysis
========================================================

This module provides comprehensive evaluation tools:
1. Classification metrics (accuracy, precision, recall, F1)
2. Confusion matrix visualization
3. ROC and Precision-Recall curves
4. Per-class performance analysis
5. Grad-CAM visualization for model interpretability
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Optional, List, Dict
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
import pandas as pd

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import RESULTS_DIR


class MedicalModelEvaluator:
    """
    Comprehensive model evaluation for medical image classification.
    
    Features:
    - Multiple classification metrics
    - Confusion matrix visualization
    - ROC and PR curves
    - Per-class analysis
    - Threshold optimization
    - Result export
    
    Example:
        >>> evaluator = MedicalModelEvaluator(model, class_names=["Normal", "Pneumonia"])
        >>> results = evaluator.evaluate(test_generator)
        >>> evaluator.plot_confusion_matrix()
        >>> evaluator.plot_roc_curve()
    """
    
    def __init__(
        self,
        model: keras.Model,
        class_names: List[str],
        output_dir: Optional[str] = None
    ):
        """
        Initialize the evaluator.
        
        Args:
            model: Trained Keras model
            class_names: List of class names
            output_dir: Directory for saving results
        """
        self.model = model
        self.class_names = class_names
        self.num_classes = len(class_names)
        
        self.output_dir = output_dir or RESULTS_DIR
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Will be populated after evaluation
        self.y_true = None
        self.y_pred = None
        self.y_pred_proba = None
        self.results = {}
        
    def evaluate(
        self,
        test_generator,
        threshold: float = 0.5,
        verbose: bool = True
    ) -> Dict:
        """
        Perform comprehensive model evaluation.
        
        Args:
            test_generator: Test data generator
            threshold: Classification threshold for binary classification
            verbose: Whether to print results
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        print(f"\n{'='*60}")
        print("Model Evaluation")
        print(f"{'='*60}")
        
        # Get predictions
        print("Generating predictions...")
        self.y_pred_proba = self.model.predict(test_generator, verbose=1)
        
        # Get true labels
        self.y_true = test_generator.classes
        
        # Convert probabilities to class predictions
        if self.num_classes == 2:
            self.y_pred = (self.y_pred_proba.flatten() > threshold).astype(int)
        else:
            self.y_pred = np.argmax(self.y_pred_proba, axis=1)
        
        # Calculate metrics
        self.results = self._calculate_metrics()
        
        if verbose:
            self._print_results()
        
        # Save results
        self._save_results()
        
        return self.results
    
    def _calculate_metrics(self) -> Dict:
        """Calculate all evaluation metrics."""
        results = {}
        
        # Basic metrics
        results["accuracy"] = accuracy_score(self.y_true, self.y_pred)
        
        # Per-class and average metrics
        average_types = ["micro", "macro", "weighted"]
        
        for avg in average_types:
            results[f"precision_{avg}"] = precision_score(
                self.y_true, self.y_pred, average=avg, zero_division=0
            )
            results[f"recall_{avg}"] = recall_score(
                self.y_true, self.y_pred, average=avg, zero_division=0
            )
            results[f"f1_{avg}"] = f1_score(
                self.y_true, self.y_pred, average=avg, zero_division=0
            )
        
        # AUC-ROC (for binary or multi-class with probabilities)
        try:
            if self.num_classes == 2:
                results["auc_roc"] = roc_auc_score(self.y_true, self.y_pred_proba.flatten())
            else:
                results["auc_roc"] = roc_auc_score(
                    self.y_true, self.y_pred_proba, 
                    multi_class="ovr", average="weighted"
                )
        except Exception as e:
            results["auc_roc"] = None
            print(f"Could not calculate AUC-ROC: {e}")
        
        # Confusion matrix
        results["confusion_matrix"] = confusion_matrix(self.y_true, self.y_pred)
        
        # Classification report
        results["classification_report"] = classification_report(
            self.y_true, self.y_pred,
            target_names=self.class_names,
            output_dict=True
        )
        
        # Per-class metrics
        results["per_class_metrics"] = {}
        for i, class_name in enumerate(self.class_names):
            class_mask = self.y_true == i
            class_pred = self.y_pred[class_mask]
            class_true = self.y_true[class_mask]
            
            results["per_class_metrics"][class_name] = {
                "total_samples": int(np.sum(class_mask)),
                "correct_predictions": int(np.sum(class_pred == class_true)),
                "accuracy": float(np.mean(class_pred == i)) if np.sum(class_mask) > 0 else 0
            }
        
        return results
    
    def _print_results(self):
        """Print evaluation results in a formatted way."""
        print(f"\n{'='*60}")
        print("EVALUATION RESULTS")
        print(f"{'='*60}")
        
        print(f"\n📊 Overall Metrics:")
        print(f"   Accuracy:     {self.results['accuracy']:.4f} ({self.results['accuracy']*100:.2f}%)")
        print(f"   Precision:    {self.results['precision_weighted']:.4f}")
        print(f"   Recall:       {self.results['recall_weighted']:.4f}")
        print(f"   F1-Score:     {self.results['f1_weighted']:.4f}")
        if self.results['auc_roc'] is not None:
            print(f"   AUC-ROC:      {self.results['auc_roc']:.4f}")
        
        print(f"\n📋 Per-Class Performance:")
        print("-" * 50)
        print(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 50)
        
        for class_name in self.class_names:
            report = self.results['classification_report'][class_name]
            print(f"{class_name:<20} {report['precision']:<12.4f} {report['recall']:<12.4f} {report['f1-score']:<12.4f}")
        
        print("-" * 50)
        
        print(f"\n📈 Confusion Matrix:")
        cm = self.results['confusion_matrix']
        print(pd.DataFrame(
            cm,
            index=[f"True: {cn}" for cn in self.class_names],
            columns=[f"Pred: {cn}" for cn in self.class_names]
        ))
        
        print(f"\n{'='*60}")
    
    def _save_results(self):
        """Save evaluation results to files."""
        # Save metrics to JSON
        import json
        
        # Convert numpy arrays to lists for JSON serialization
        results_json = {}
        for key, value in self.results.items():
            if isinstance(value, np.ndarray):
                results_json[key] = value.tolist()
            elif isinstance(value, dict):
                results_json[key] = value
            else:
                results_json[key] = value
        
        json_path = os.path.join(self.output_dir, "evaluation_results.json")
        with open(json_path, "w") as f:
            json.dump(results_json, f, indent=2)
        
        print(f"\nResults saved to: {json_path}")
    
    def plot_confusion_matrix(
        self,
        normalize: bool = True,
        save_path: Optional[str] = None,
        show: bool = True
    ):
        """
        Plot confusion matrix heatmap.
        
        The confusion matrix shows:
        - True Positives: Correctly identified positive cases
        - True Negatives: Correctly identified negative cases
        - False Positives: Healthy patients wrongly classified as diseased
        - False Negatives: Diseased patients missed (critical in medical)
        
        Args:
            normalize: Whether to normalize values
            save_path: Path to save the plot
            show: Whether to display the plot
        """
        cm = self.results['confusion_matrix']
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2%'
            title = 'Normalized Confusion Matrix'
        else:
            fmt = 'd'
            title = 'Confusion Matrix'
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            square=True,
            linewidths=0.5,
            cbar_kws={'label': 'Proportion' if normalize else 'Count'}
        )
        
        plt.title(title, fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        
        # Add interpretation text for binary classification
        if self.num_classes == 2:
            tn, fp, fn, tp = cm.ravel() if not normalize else (cm * cm.sum(axis=1)[:, np.newaxis]).ravel()
            plt.figtext(
                0.5, -0.05,
                f"TN: {tn:.0f} | FP: {fp:.0f} | FN: {fn:.0f} | TP: {tp:.0f}",
                ha='center', fontsize=10, style='italic'
            )
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, "confusion_matrix.png")
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_roc_curve(
        self,
        save_path: Optional[str] = None,
        show: bool = True
    ):
        """
        Plot ROC (Receiver Operating Characteristic) curve.
        
        ROC curve shows:
        - Trade-off between True Positive Rate and False Positive Rate
        - AUC (Area Under Curve) indicates model performance
        - AUC = 1.0: Perfect classifier
        - AUC = 0.5: Random classifier
        
        Args:
            save_path: Path to save the plot
            show: Whether to display the plot
        """
        plt.figure(figsize=(10, 8))
        
        if self.num_classes == 2:
            # Binary classification
            fpr, tpr, thresholds = roc_curve(self.y_true, self.y_pred_proba.flatten())
            roc_auc = auc(fpr, tpr)
            
            plt.plot(
                fpr, tpr,
                color='darkorange',
                lw=2,
                label=f'ROC Curve (AUC = {roc_auc:.4f})'
            )
            
            # Find optimal threshold
            optimal_idx = np.argmax(tpr - fpr)
            optimal_threshold = thresholds[optimal_idx]
            plt.scatter(
                fpr[optimal_idx], tpr[optimal_idx],
                color='red', s=100, zorder=5,
                label=f'Optimal Threshold = {optimal_threshold:.3f}'
            )
            
        else:
            # Multi-class: One-vs-Rest
            from sklearn.preprocessing import label_binarize
            y_true_bin = label_binarize(self.y_true, classes=range(self.num_classes))
            
            colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, self.num_classes))
            
            for i, (class_name, color) in enumerate(zip(self.class_names, colors)):
                fpr, tpr, _ = roc_curve(y_true_bin[:, i], self.y_pred_proba[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(
                    fpr, tpr,
                    color=color,
                    lw=2,
                    label=f'{class_name} (AUC = {roc_auc:.4f})'
                )
        
        # Plot random classifier line
        plt.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - Model Performance', fontsize=16, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, "roc_curve.png")
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"ROC curve saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_precision_recall_curve(
        self,
        save_path: Optional[str] = None,
        show: bool = True
    ):
        """
        Plot Precision-Recall curve.
        
        Important for imbalanced medical datasets where:
        - High precision: Few false alarms (important for screening)
        - High recall: Few missed cases (critical for disease detection)
        
        Args:
            save_path: Path to save the plot
            show: Whether to display the plot
        """
        plt.figure(figsize=(10, 8))
        
        if self.num_classes == 2:
            precision, recall, thresholds = precision_recall_curve(
                self.y_true, self.y_pred_proba.flatten()
            )
            pr_auc = auc(recall, precision)
            
            plt.plot(
                recall, precision,
                color='blue',
                lw=2,
                label=f'PR Curve (AUC = {pr_auc:.4f})'
            )
            
            # Add F1 score contours
            f_scores = np.linspace(0.2, 0.8, num=4)
            for f_score in f_scores:
                x = np.linspace(0.01, 1)
                y = f_score * x / (2 * x - f_score)
                plt.plot(x[y >= 0], y[y >= 0], color='gray', alpha=0.2)
                plt.annotate(f'F1={f_score:.1f}', xy=(0.9, y[45] + 0.02), fontsize=8)
        
        else:
            # Multi-class
            from sklearn.preprocessing import label_binarize
            y_true_bin = label_binarize(self.y_true, classes=range(self.num_classes))
            
            colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, self.num_classes))
            
            for i, (class_name, color) in enumerate(zip(self.class_names, colors)):
                precision, recall, _ = precision_recall_curve(
                    y_true_bin[:, i], self.y_pred_proba[:, i]
                )
                pr_auc = auc(recall, precision)
                plt.plot(
                    recall, precision,
                    color=color,
                    lw=2,
                    label=f'{class_name} (AUC = {pr_auc:.4f})'
                )
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall (Sensitivity)', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
        plt.legend(loc='lower left', fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, "precision_recall_curve.png")
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Precision-Recall curve saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def generate_full_report(
        self,
        show_plots: bool = True
    ) -> Dict:
        """
        Generate a comprehensive evaluation report with all visualizations.
        
        Args:
            show_plots: Whether to display plots
            
        Returns:
            Dictionary with all results
        """
        print("\n" + "="*60)
        print("GENERATING COMPREHENSIVE EVALUATION REPORT")
        print("="*60)
        
        # Generate all plots
        self.plot_confusion_matrix(normalize=True, show=show_plots)
        self.plot_confusion_matrix(normalize=False, 
                                  save_path=os.path.join(self.output_dir, "confusion_matrix_counts.png"),
                                  show=show_plots)
        self.plot_roc_curve(show=show_plots)
        self.plot_precision_recall_curve(show=show_plots)
        
        # Create summary report
        summary = {
            "model_name": self.model.name,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "total_test_samples": len(self.y_true),
            "overall_accuracy": self.results["accuracy"],
            "weighted_f1": self.results["f1_weighted"],
            "auc_roc": self.results["auc_roc"],
            "per_class_summary": self.results["per_class_metrics"]
        }
        
        print("\n" + "="*60)
        print("REPORT GENERATION COMPLETE")
        print("="*60)
        print(f"All results saved to: {self.output_dir}")
        
        return summary


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for model interpretability.
    
    Grad-CAM helps visualize which regions the model focuses on,
    which is crucial for medical imaging to:
    - Validate model is looking at correct anatomical regions
    - Build trust with medical professionals
    - Debug potential model issues
    
    Example:
        >>> gradcam = GradCAM(model, layer_name="conv4_2")
        >>> heatmap = gradcam.generate_heatmap(image)
        >>> gradcam.visualize(image, heatmap)
    """
    
    def __init__(
        self,
        model: keras.Model,
        layer_name: Optional[str] = None
    ):
        """
        Initialize Grad-CAM.
        
        Args:
            model: Trained Keras model
            layer_name: Name of convolutional layer to visualize
                       (defaults to last conv layer)
        """
        self.model = model
        
        if layer_name is None:
            # Find the last convolutional layer
            for layer in reversed(model.layers):
                if 'conv' in layer.name.lower():
                    layer_name = layer.name
                    break
        
        self.layer_name = layer_name
        print(f"Using layer for Grad-CAM: {layer_name}")
        
        # Create gradient model
        self.grad_model = keras.Model(
            inputs=model.input,
            outputs=[
                model.get_layer(layer_name).output,
                model.output
            ]
        )
    
    def generate_heatmap(
        self,
        image: np.ndarray,
        class_idx: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for an image.
        
        Args:
            image: Preprocessed image (H, W, C) or (1, H, W, C)
            class_idx: Class to visualize (defaults to predicted class)
            
        Returns:
            Heatmap array
        """
        # Ensure image has batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Compute gradients
        with tf.GradientTape() as tape:
            conv_output, predictions = self.grad_model(image)
            if class_idx is None:
                class_idx = np.argmax(predictions[0])
            class_output = predictions[:, class_idx] if predictions.shape[-1] > 1 else predictions
        
        # Gradient of the output with respect to the conv layer
        grads = tape.gradient(class_output, conv_output)
        
        # Average gradients spatially
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight conv outputs by gradient importance
        conv_output = conv_output[0]
        heatmap = conv_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Normalize heatmap
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        
        return heatmap.numpy()
    
    def visualize(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
        save_path: Optional[str] = None,
        show: bool = True
    ):
        """
        Overlay heatmap on original image.
        
        Args:
            image: Original image
            heatmap: Grad-CAM heatmap
            alpha: Blending factor
            save_path: Path to save visualization
            show: Whether to display
        """
        import cv2
        
        # Resize heatmap to match image size
        if len(image.shape) == 4:
            image = image[0]
        
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Convert to colormap
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Superimpose on original image
        if image.max() <= 1:
            image = (image * 255).astype(np.uint8)
        
        superimposed = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
        
        # Plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(image)
        axes[0].set_title("Original Image", fontsize=12)
        axes[0].axis("off")
        
        axes[1].imshow(heatmap_resized, cmap="jet")
        axes[1].set_title("Grad-CAM Heatmap", fontsize=12)
        axes[1].axis("off")
        
        axes[2].imshow(superimposed)
        axes[2].set_title("Overlay", fontsize=12)
        axes[2].axis("off")
        
        plt.suptitle("Grad-CAM Visualization", fontsize=14, fontweight="bold")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Grad-CAM visualization saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()


# =============================================================================
# STANDALONE EVALUATION METRICS FUNCTIONS
# =============================================================================
# These functions can be used independently or by the dashboard

def compute_evaluation_metrics(y_true: np.ndarray, y_pred: np.ndarray, average: str = 'weighted') -> Dict:
    """
    Compute core evaluation metrics: Accuracy, Precision, Recall, F1-Score.
    
    This function provides a simple, reusable way to calculate metrics
    that can be called from anywhere in the project (including dashboard).
    
    Args:
        y_true: Array of true labels (ground truth)
        y_pred: Array of predicted labels
        average: Averaging method for multi-class ('micro', 'macro', 'weighted')
                 - 'micro': Calculate metrics globally
                 - 'macro': Calculate metrics for each class, then average
                 - 'weighted': Calculate metrics for each class, weighted by support
    
    Returns:
        Dictionary containing all metrics
        
    Example:
        >>> y_true = [0, 1, 1, 0, 1]
        >>> y_pred = [0, 1, 0, 0, 1]
        >>> metrics = compute_evaluation_metrics(y_true, y_pred)
        >>> print(f"Accuracy: {metrics['accuracy']:.2%}")
    
    How Metrics are Computed:
    -------------------------
    1. ACCURACY = (TP + TN) / (TP + TN + FP + FN)
       - Proportion of correct predictions out of all predictions
       - Example: 80 correct out of 100 = 80% accuracy
    
    2. PRECISION = TP / (TP + FP)
       - Of all positive predictions, how many were actually positive
       - "How precise are the positive predictions?"
       - High precision = few false alarms
    
    3. RECALL = TP / (TP + FN)
       - Of all actual positives, how many were correctly identified
       - Also called Sensitivity or True Positive Rate
       - High recall = few missed cases
    
    4. F1-SCORE = 2 * (Precision * Recall) / (Precision + Recall)
       - Harmonic mean of Precision and Recall
       - Balances both metrics into a single score
       - Useful when you need balance between precision and recall
    
    Where:
        TP = True Positives (correctly predicted positive)
        TN = True Negatives (correctly predicted negative)
        FP = False Positives (incorrectly predicted positive)
        FN = False Negatives (incorrectly predicted negative)
    """
    # Convert to numpy arrays if needed
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    # Calculate core metrics using sklearn
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0)
    }
    
    # Add percentage versions for easy display
    metrics['accuracy_pct'] = metrics['accuracy'] * 100
    metrics['precision_pct'] = metrics['precision'] * 100
    metrics['recall_pct'] = metrics['recall'] * 100
    metrics['f1_score_pct'] = metrics['f1_score'] * 100
    
    # Add sample counts
    metrics['total_samples'] = len(y_true)
    metrics['correct_predictions'] = int(np.sum(y_true == y_pred))
    metrics['incorrect_predictions'] = int(np.sum(y_true != y_pred))
    
    return metrics


def display_metrics(metrics: Dict, title: str = "Evaluation Metrics") -> None:
    """
    Display evaluation metrics in a clean, formatted way.
    
    Args:
        metrics: Dictionary from compute_evaluation_metrics()
        title: Title for the display
        
    Example:
        >>> metrics = compute_evaluation_metrics(y_true, y_pred)
        >>> display_metrics(metrics, "Model Performance")
    """
    print("\n" + "=" * 60)
    print(f"📊 {title}")
    print("=" * 60)
    print(f"  Total Samples:      {metrics['total_samples']}")
    print(f"  Correct:            {metrics['correct_predictions']}")
    print(f"  Incorrect:          {metrics['incorrect_predictions']}")
    print("-" * 60)
    print(f"  ACCURACY:           {metrics['accuracy']:.4f}  ({metrics['accuracy_pct']:.2f}%)")
    print(f"  PRECISION:          {metrics['precision']:.4f}  ({metrics['precision_pct']:.2f}%)")
    print(f"  RECALL:             {metrics['recall']:.4f}  ({metrics['recall_pct']:.2f}%)")
    print(f"  F1-SCORE:           {metrics['f1_score']:.4f}  ({metrics['f1_score_pct']:.2f}%)")
    print("=" * 60 + "\n")


def get_metrics_for_dashboard(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """
    Get evaluation metrics formatted for dashboard display.
    
    Returns metrics in a format optimized for UI/dashboard integration.
    
    Args:
        y_true: Array of true labels
        y_pred: Array of predicted labels
        
    Returns:
        Dictionary with dashboard-ready metrics
        
    Example:
        >>> dashboard_data = get_metrics_for_dashboard(y_true, y_pred)
        >>> st.metric("Accuracy", f"{dashboard_data['accuracy_display']}")
    """
    metrics = compute_evaluation_metrics(y_true, y_pred)
    
    return {
        'accuracy': metrics['accuracy'],
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1_score': metrics['f1_score'],
        'accuracy_display': f"{metrics['accuracy_pct']:.1f}%",
        'precision_display': f"{metrics['precision_pct']:.1f}%",
        'recall_display': f"{metrics['recall_pct']:.1f}%",
        'f1_score_display': f"{metrics['f1_score_pct']:.1f}%",
        'total_samples': metrics['total_samples'],
        'correct': metrics['correct_predictions'],
        'incorrect': metrics['incorrect_predictions']
    }


def evaluate_predictions(y_true, y_pred, class_names: List[str] = None, verbose: bool = True) -> Dict:
    """
    Complete evaluation of model predictions with optional class names.
    
    This is a convenience function that combines metric computation,
    display, and optional per-class breakdown.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels  
        class_names: Optional list of class names for detailed report
        verbose: Whether to print results
        
    Returns:
        Complete metrics dictionary
    """
    # Compute core metrics
    metrics = compute_evaluation_metrics(y_true, y_pred)
    
    # Display if verbose
    if verbose:
        display_metrics(metrics)
    
    # Add confusion matrix
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
    
    # Add classification report if class names provided
    if class_names:
        metrics['classification_report'] = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True
        )
        
        if verbose:
            print("📋 Classification Report:")
            print(classification_report(y_true, y_pred, target_names=class_names))
    
    return metrics


# =============================================================================
# MODULE MAIN
# =============================================================================

if __name__ == "__main__":
    print("Medical Model Evaluation Module")
    print("=" * 50)
    print("\nThis module provides:")
    print("  1. MedicalModelEvaluator - Comprehensive evaluation")
    print("  2. Confusion matrix visualization")
    print("  3. ROC and Precision-Recall curves")
    print("  4. GradCAM for model interpretability")
    print("  5. compute_evaluation_metrics() - Simple metrics calculation")
    print("  6. get_metrics_for_dashboard() - Dashboard-ready metrics")
    
    print("\nExample usage:")
    print("""
    from src.evaluate import MedicalModelEvaluator, GradCAM
    from src.evaluate import compute_evaluation_metrics, display_metrics
    
    # ===== Simple Metrics Calculation =====
    y_true = [0, 1, 1, 0, 1, 0, 1, 1]
    y_pred = [0, 1, 0, 0, 1, 0, 1, 1]
    
    # Calculate metrics
    metrics = compute_evaluation_metrics(y_true, y_pred)
    display_metrics(metrics, "Model Evaluation Results")
    
    # Get metrics for dashboard
    from src.evaluate import get_metrics_for_dashboard
    dashboard_metrics = get_metrics_for_dashboard(y_true, y_pred)
    print(f"Dashboard ready: {dashboard_metrics['accuracy_display']}")
    
    # ===== Full Model Evaluation =====
    model = keras.models.load_model("models/best_model.keras")
    
    evaluator = MedicalModelEvaluator(
        model, 
        class_names=["Normal", "Pneumonia"]
    )
    
    results = evaluator.evaluate(test_generator)
    evaluator.generate_full_report()
    
    # Grad-CAM visualization
    gradcam = GradCAM(model)
    heatmap = gradcam.generate_heatmap(test_image)
    gradcam.visualize(test_image, heatmap)
    """)
    
    # Demo with sample data
    print("\n" + "=" * 50)
    print("DEMO: Running with sample data")
    print("=" * 50)
    
    # Sample predictions
    y_true_demo = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 1])
    y_pred_demo = np.array([0, 1, 0, 0, 1, 0, 1, 1, 0, 1])
    
    # Calculate and display metrics
    demo_metrics = compute_evaluation_metrics(y_true_demo, y_pred_demo)
    display_metrics(demo_metrics, "Demo Evaluation Results")
