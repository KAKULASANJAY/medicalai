"""
Model Training Pipeline for Medical Image Analysis
===================================================

This module provides:
1. Complete training pipeline with callbacks
2. Learning rate scheduling
3. Early stopping and checkpointing
4. Training history visualization
5. Fine-tuning strategies
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
    CSVLogger,
    LearningRateScheduler
)
from datetime import datetime
from typing import Tuple, Optional, Dict, List
import matplotlib.pyplot as plt
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import TRAINING_CONFIG, MODELS_DIR, LOGS_DIR, RESULTS_DIR


class MedicalImageTrainer:
    """
    Complete training pipeline for medical image classification.
    
    Features:
    - Automatic callback setup
    - Training with class weights
    - Learning rate scheduling
    - Model checkpointing
    - Training visualization
    - Fine-tuning support
    
    Example:
        >>> trainer = MedicalImageTrainer(model, "chest_xray_classifier")
        >>> history = trainer.train(train_gen, val_gen, epochs=50)
        >>> trainer.plot_training_history()
    """
    
    def __init__(
        self,
        model: keras.Model,
        experiment_name: str,
        output_dir: Optional[str] = None
    ):
        """
        Initialize the trainer.
        
        Args:
            model: Compiled Keras model
            experiment_name: Name for this training experiment
            output_dir: Directory for saving outputs
        """
        self.model = model
        self.experiment_name = experiment_name
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Set up directories
        if output_dir is None:
            output_dir = MODELS_DIR
        
        self.experiment_dir = os.path.join(
            output_dir, 
            f"{experiment_name}_{self.timestamp}"
        )
        os.makedirs(self.experiment_dir, exist_ok=True)
        
        # Training history
        self.history = None
        self.training_config = {}
        
    def get_callbacks(
        self,
        early_stopping_patience: int = 10,
        reduce_lr_patience: int = 5,
        monitor: str = "val_loss"
    ) -> List[keras.callbacks.Callback]:
        """
        Create a comprehensive set of training callbacks.
        
        Callbacks include:
        1. EarlyStopping - Prevent overfitting
        2. ModelCheckpoint - Save best model
        3. ReduceLROnPlateau - Adaptive learning rate
        4. TensorBoard - Training visualization
        5. CSVLogger - Log metrics to file
        
        Args:
            early_stopping_patience: Epochs to wait before stopping
            reduce_lr_patience: Epochs to wait before reducing LR
            monitor: Metric to monitor for callbacks
            
        Returns:
            List of callback objects
        """
        callbacks = []
        
        # 1. Early Stopping
        # Stops training when validation loss stops improving
        early_stopping = EarlyStopping(
            monitor=monitor,
            patience=early_stopping_patience,
            verbose=1,
            mode="min" if "loss" in monitor else "max",
            restore_best_weights=True  # Restore best model at end
        )
        callbacks.append(early_stopping)
        
        # 2. Model Checkpoint
        # Saves the best model based on validation metric
        checkpoint_path = os.path.join(
            self.experiment_dir, 
            "best_model.keras"
        )
        model_checkpoint = ModelCheckpoint(
            filepath=checkpoint_path,
            monitor=monitor,
            verbose=1,
            save_best_only=True,
            mode="min" if "loss" in monitor else "max"
        )
        callbacks.append(model_checkpoint)
        
        # 3. Reduce Learning Rate on Plateau
        # Reduces LR when metric stops improving
        reduce_lr = ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,  # Reduce by half
            patience=reduce_lr_patience,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # 4. TensorBoard
        # Enables visualization in TensorBoard
        log_dir = os.path.join(LOGS_DIR, f"{self.experiment_name}_{self.timestamp}")
        tensorboard = TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            write_images=True,
            update_freq="epoch"
        )
        callbacks.append(tensorboard)
        
        # 5. CSV Logger
        # Logs all metrics to a CSV file
        csv_path = os.path.join(self.experiment_dir, "training_log.csv")
        csv_logger = CSVLogger(csv_path, append=True)
        callbacks.append(csv_logger)
        
        return callbacks
    
    def train(
        self,
        train_generator,
        val_generator,
        epochs: int = 50,
        class_weights: Optional[Dict] = None,
        callbacks: Optional[List] = None,
        verbose: int = 1
    ) -> keras.callbacks.History:
        """
        Train the model with the given data.
        
        Args:
            train_generator: Training data generator
            val_generator: Validation data generator
            epochs: Number of training epochs
            class_weights: Optional class weights for imbalanced data
            callbacks: Optional list of callbacks (uses defaults if None)
            verbose: Verbosity level
            
        Returns:
            Training history object
        """
        # Store configuration
        self.training_config = {
            "epochs": epochs,
            "batch_size": train_generator.batch_size if hasattr(train_generator, 'batch_size') else None,
            "train_samples": train_generator.samples if hasattr(train_generator, 'samples') else len(train_generator),
            "val_samples": val_generator.samples if hasattr(val_generator, 'samples') else len(val_generator),
            "class_weights": class_weights,
            "timestamp": self.timestamp
        }
        
        # Save config
        config_path = os.path.join(self.experiment_dir, "config.json")
        with open(config_path, "w") as f:
            json.dump(self.training_config, f, indent=2, default=str)
        
        # Get callbacks if not provided
        if callbacks is None:
            callbacks = self.get_callbacks()
        
        print(f"\n{'='*60}")
        print(f"Starting Training: {self.experiment_name}")
        print(f"{'='*60}")
        print(f"Model: {self.model.name}")
        print(f"Epochs: {epochs}")
        print(f"Output Directory: {self.experiment_dir}")
        print(f"{'='*60}\n")
        
        # Train the model
        self.history = self.model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=verbose
        )
        
        # Save final model
        final_model_path = os.path.join(self.experiment_dir, "final_model.keras")
        self.model.save(final_model_path)
        print(f"\nFinal model saved to: {final_model_path}")
        
        # Save training history
        self.save_history()
        
        return self.history
    
    def save_history(self):
        """Save training history to JSON file."""
        if self.history is None:
            return
        
        history_dict = {
            key: [float(val) for val in values]
            for key, values in self.history.history.items()
        }
        
        history_path = os.path.join(self.experiment_dir, "history.json")
        with open(history_path, "w") as f:
            json.dump(history_dict, f, indent=2)
        
        print(f"Training history saved to: {history_path}")
    
    def plot_training_history(
        self,
        save_path: Optional[str] = None,
        show: bool = True
    ):
        """
        Visualize training history with loss and metrics plots.
        
        Creates a comprehensive visualization showing:
        - Training and validation loss curves
        - Accuracy curves
        - Other metrics (precision, recall, AUC)
        
        Args:
            save_path: Path to save the plot
            show: Whether to display the plot
        """
        if self.history is None:
            print("No training history available.")
            return
        
        history = self.history.history
        epochs = range(1, len(history["loss"]) + 1)
        
        # Determine number of subplots needed
        metrics = [key for key in history.keys() if not key.startswith("val_")]
        n_metrics = len(metrics)
        n_cols = min(2, n_metrics)
        n_rows = (n_metrics + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4*n_rows))
        if n_metrics == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            
            # Plot training metric
            ax.plot(epochs, history[metric], "b-", label=f"Training {metric}", linewidth=2)
            
            # Plot validation metric if available
            val_metric = f"val_{metric}"
            if val_metric in history:
                ax.plot(epochs, history[val_metric], "r-", label=f"Validation {metric}", linewidth=2)
            
            ax.set_title(f"{metric.capitalize()} Over Epochs", fontsize=12, fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(metric.capitalize())
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add best value annotation
            if val_metric in history:
                if "loss" in metric:
                    best_epoch = np.argmin(history[val_metric]) + 1
                    best_value = min(history[val_metric])
                else:
                    best_epoch = np.argmax(history[val_metric]) + 1
                    best_value = max(history[val_metric])
                ax.axvline(x=best_epoch, color="g", linestyle="--", alpha=0.7)
                ax.annotate(
                    f"Best: {best_value:.4f}\nEpoch: {best_epoch}",
                    xy=(best_epoch, best_value),
                    xytext=(10, 10),
                    textcoords="offset points",
                    fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7)
                )
        
        # Hide unused subplots
        for idx in range(n_metrics, len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle(
            f"Training History: {self.experiment_name}",
            fontsize=14,
            fontweight="bold"
        )
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.experiment_dir, "training_history.png")
        
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training plot saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def fine_tune(
        self,
        train_generator,
        val_generator,
        unfreeze_layers: int = 50,
        learning_rate: float = 1e-5,
        epochs: int = 20,
        class_weights: Optional[Dict] = None
    ) -> keras.callbacks.History:
        """
        Fine-tune the model by unfreezing top layers.
        
        Fine-tuning strategy:
        1. Start with frozen pretrained base
        2. Train only classification head
        3. Unfreeze top layers of base
        4. Train with very low learning rate
        
        Args:
            train_generator: Training data generator
            val_generator: Validation data generator
            unfreeze_layers: Number of layers to unfreeze from top
            learning_rate: Lower learning rate for fine-tuning
            epochs: Additional epochs for fine-tuning
            class_weights: Optional class weights
            
        Returns:
            Fine-tuning history
        """
        print(f"\n{'='*60}")
        print("Starting Fine-Tuning Phase")
        print(f"{'='*60}")
        print(f"Unfreezing top {unfreeze_layers} layers")
        print(f"Learning rate: {learning_rate}")
        print(f"{'='*60}\n")
        
        # Unfreeze layers
        for layer in self.model.layers[-unfreeze_layers:]:
            layer.trainable = True
        
        # Recompile with lower learning rate
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss=self.model.loss,
            metrics=self.model.metrics
        )
        
        # Get callbacks for fine-tuning
        callbacks = self.get_callbacks(
            early_stopping_patience=5,
            reduce_lr_patience=3
        )
        
        # Continue training
        fine_tune_history = self.model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )
        
        # Save fine-tuned model
        fine_tuned_path = os.path.join(self.experiment_dir, "fine_tuned_model.keras")
        self.model.save(fine_tuned_path)
        print(f"\nFine-tuned model saved to: {fine_tuned_path}")
        
        return fine_tune_history


def create_lr_scheduler(
    initial_lr: float = 0.001,
    decay_type: str = "cosine",
    warmup_epochs: int = 5,
    total_epochs: int = 50
) -> LearningRateScheduler:
    """
    Create a learning rate scheduler with warmup.
    
    Learning rate scheduling improves training:
    - Warmup: Gradual increase at start prevents instability
    - Decay: Gradual decrease helps fine-tune weights
    
    Args:
        initial_lr: Initial learning rate
        decay_type: 'cosine', 'exponential', or 'step'
        warmup_epochs: Number of warmup epochs
        total_epochs: Total training epochs
        
    Returns:
        LearningRateScheduler callback
    """
    def scheduler(epoch, lr):
        # Warmup phase
        if epoch < warmup_epochs:
            return initial_lr * (epoch + 1) / warmup_epochs
        
        # Decay phase
        if decay_type == "cosine":
            # Cosine annealing
            progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
            return initial_lr * 0.5 * (1 + np.cos(np.pi * progress))
        
        elif decay_type == "exponential":
            # Exponential decay
            return initial_lr * np.exp(-0.1 * (epoch - warmup_epochs))
        
        elif decay_type == "step":
            # Step decay every 10 epochs
            return initial_lr * (0.5 ** ((epoch - warmup_epochs) // 10))
        
        return lr
    
    return LearningRateScheduler(scheduler, verbose=1)


if __name__ == "__main__":
    print("Medical Image Training Pipeline")
    print("=" * 50)
    print("\nThis module provides:")
    print("  1. MedicalImageTrainer - Complete training pipeline")
    print("  2. Comprehensive callbacks setup")
    print("  3. Training visualization")
    print("  4. Fine-tuning support")
    print("  5. Learning rate scheduling")
    
    print("\nExample usage:")
    print("""
    from src.model import MedicalImageCNN, compile_model
    from src.data_loader import MedicalDataLoader
    from src.train import MedicalImageTrainer
    
    # Create model
    factory = MedicalImageCNN(input_shape=(224, 224, 3), num_classes=2)
    model = factory.build_model("resnet50")
    model = compile_model(model)
    
    # Create data loaders
    loader = MedicalDataLoader(data_dir="data/chest_xray")
    train_gen, val_gen = loader.create_generators_from_directory()
    
    # Train
    trainer = MedicalImageTrainer(model, "chest_xray_classifier")
    history = trainer.train(
        train_gen, 
        val_gen, 
        epochs=50,
        class_weights=loader.class_weights
    )
    
    # Visualize
    trainer.plot_training_history()
    """)
