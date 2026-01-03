"""
Main Training Script for Medical Image Analysis
================================================

This script provides a complete pipeline for:
1. Loading and preparing medical image datasets
2. Building and compiling CNN models
3. Training with best practices
4. Evaluating model performance
5. Saving trained models

Usage:
    python main.py --data_dir data/chest_xray --architecture resnet50 --epochs 50
    python main.py --help
"""

import os
import sys
import argparse
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import (
    TRAINING_CONFIG, 
    MODEL_CONFIG, 
    IMAGE_CONFIG,
    MODELS_DIR,
    DATA_DIR
)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a medical image classification model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --data_dir data/chest_xray --epochs 50
  python main.py --architecture efficientnet_b0 --use_pretrained
  python main.py --data_dir data/brain_mri --num_classes 2 --batch_size 16
        """
    )
    
    # Data arguments
    parser.add_argument(
        "--data_dir",
        type=str,
        default=os.path.join(DATA_DIR, "chest_xray"),
        help="Path to dataset directory"
    )
    
    # Model arguments
    parser.add_argument(
        "--architecture",
        type=str,
        default="custom_cnn",
        choices=["custom_cnn", "vgg16", "resnet50", "efficientnet_b0", 
                 "efficientnet_b3", "densenet121", "attention_cnn"],
        help="Model architecture to use"
    )
    
    parser.add_argument(
        "--use_pretrained",
        action="store_true",
        help="Use pretrained ImageNet weights"
    )
    
    parser.add_argument(
        "--num_classes",
        type=int,
        default=2,
        help="Number of output classes"
    )
    
    # Training arguments
    parser.add_argument(
        "--epochs",
        type=int,
        default=TRAINING_CONFIG["epochs"],
        help="Number of training epochs"
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=TRAINING_CONFIG["batch_size"],
        help="Batch size for training"
    )
    
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=TRAINING_CONFIG["learning_rate"],
        help="Initial learning rate"
    )
    
    parser.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="Input image size (square)"
    )
    
    # Fine-tuning
    parser.add_argument(
        "--fine_tune",
        action="store_true",
        help="Perform fine-tuning after initial training"
    )
    
    parser.add_argument(
        "--fine_tune_epochs",
        type=int,
        default=20,
        help="Number of fine-tuning epochs"
    )
    
    # Output
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="medical_classifier",
        help="Name for this experiment"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default=MODELS_DIR,
        help="Directory to save outputs"
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    
    # Parse arguments
    args = parse_arguments()
    
    print("\n" + "="*70)
    print("MEDICAL IMAGE ANALYSIS - TRAINING PIPELINE")
    print("="*70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # ========================================================================
    # STEP 1: Import Required Modules
    # ========================================================================
    print("\n[1/6] Importing modules...")
    
    import tensorflow as tf
    from src.data_loader import MedicalDataLoader
    from src.model import MedicalImageCNN, compile_model, get_model_summary
    from src.train import MedicalImageTrainer
    from src.evaluate import MedicalModelEvaluator
    
    print(f"  • TensorFlow version: {tf.__version__}")
    print(f"  • GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
    
    # ========================================================================
    # STEP 2: Prepare Data
    # ========================================================================
    print("\n[2/6] Preparing data...")
    
    # Check if data directory exists
    if not os.path.exists(args.data_dir):
        print(f"\n❌ Error: Data directory not found: {args.data_dir}")
        print("\nTo get started, download a dataset:")
        print("  1. Chest X-Ray: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia")
        print("  2. Brain MRI: https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection")
        print("\nExtract to the data/ directory and run again.")
        return
    
    # Create data loader
    data_loader = MedicalDataLoader(
        data_dir=args.data_dir,
        target_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        validation_split=TRAINING_CONFIG["validation_split"]
    )
    
    # Create generators
    train_gen, val_gen = data_loader.create_generators_from_directory()
    
    class_names = data_loader.class_names
    num_classes = len(class_names)
    
    # ========================================================================
    # STEP 3: Build Model
    # ========================================================================
    print("\n[3/6] Building model...")
    
    model_factory = MedicalImageCNN(
        input_shape=(args.image_size, args.image_size, 3),
        num_classes=num_classes,
        dropout_rate=MODEL_CONFIG["dropout_rate"]
    )
    
    model = model_factory.build_model(
        architecture=args.architecture,
        use_pretrained=args.use_pretrained
    )
    
    model = compile_model(
        model,
        learning_rate=args.learning_rate,
        num_classes=num_classes
    )
    
    # Print model summary
    summary = get_model_summary(model)
    print(f"\n  Model: {summary['name']}")
    print(f"  Total Parameters: {summary['total_params']:,}")
    print(f"  Trainable Parameters: {summary['trainable_params']:,}")
    print(f"  Input Shape: {summary['input_shape']}")
    
    # ========================================================================
    # STEP 4: Train Model
    # ========================================================================
    print("\n[4/6] Training model...")
    
    trainer = MedicalImageTrainer(
        model=model,
        experiment_name=args.experiment_name,
        output_dir=args.output_dir
    )
    
    history = trainer.train(
        train_generator=train_gen,
        val_generator=val_gen,
        epochs=args.epochs,
        class_weights=data_loader.class_weights
    )
    
    # Plot training history
    trainer.plot_training_history(show=False)
    
    # ========================================================================
    # STEP 5: Fine-tune (Optional)
    # ========================================================================
    if args.fine_tune and args.use_pretrained:
        print("\n[5/6] Fine-tuning model...")
        
        fine_tune_history = trainer.fine_tune(
            train_generator=train_gen,
            val_generator=val_gen,
            unfreeze_layers=50,
            learning_rate=args.learning_rate / 10,
            epochs=args.fine_tune_epochs,
            class_weights=data_loader.class_weights
        )
    else:
        print("\n[5/6] Skipping fine-tuning...")
    
    # ========================================================================
    # STEP 6: Evaluate Model
    # ========================================================================
    print("\n[6/6] Evaluating model...")
    
    # Check for test directory
    test_dir = os.path.join(args.data_dir, "test")
    if os.path.exists(test_dir):
        # Create test generator
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        test_datagen = ImageDataGenerator(rescale=1./255)
        test_gen = test_datagen.flow_from_directory(
            test_dir,
            target_size=(args.image_size, args.image_size),
            batch_size=args.batch_size,
            class_mode="binary" if num_classes == 2 else "categorical",
            shuffle=False
        )
        
        # Evaluate
        evaluator = MedicalModelEvaluator(
            model=model,
            class_names=class_names,
            output_dir=trainer.experiment_dir
        )
        
        results = evaluator.evaluate(test_gen)
        evaluator.generate_full_report(show_plots=False)
        
        print("\n" + "="*70)
        print("FINAL RESULTS")
        print("="*70)
        print(f"  Test Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
        print(f"  Test F1-Score: {results['f1_weighted']:.4f}")
        if results['auc_roc']:
            print(f"  Test AUC-ROC: {results['auc_roc']:.4f}")
    else:
        print("  No test directory found. Using validation set for final metrics.")
        val_loss, val_acc = model.evaluate(val_gen)[:2]
        print(f"  Validation Accuracy: {val_acc:.4f}")
    
    # ========================================================================
    # COMPLETE
    # ========================================================================
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nOutputs saved to: {trainer.experiment_dir}")
    print("\nFiles generated:")
    for f in os.listdir(trainer.experiment_dir):
        print(f"  • {f}")
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("""
1. Review training history plot to check for overfitting
2. Examine confusion matrix for class-specific performance
3. Use Grad-CAM to visualize model attention regions
4. Deploy the model:
   - Streamlit: streamlit run app/streamlit_app.py
   - Flask API: python app/flask_app.py
    """)


if __name__ == "__main__":
    main()
