"""
Data Loading and Augmentation Pipeline
=======================================

This module handles:
1. Loading medical image datasets
2. Data augmentation for training
3. Creating TensorFlow data pipelines
4. Handling class imbalance
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from typing import Tuple, Optional, Dict, List
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd


class MedicalDataLoader:
    """
    Data loader for medical image datasets.
    
    Supports two common dataset structures:
    1. Directory structure: data/train/class1/, data/train/class2/
    2. DataFrame structure: CSV with image_path and label columns
    
    Example:
        >>> loader = MedicalDataLoader(
        ...     data_dir="data/chest_xray",
        ...     target_size=(224, 224),
        ...     batch_size=32
        ... )
        >>> train_gen, val_gen = loader.create_generators()
    """
    
    def __init__(
        self,
        data_dir: str,
        target_size: Tuple[int, int] = (224, 224),
        batch_size: int = 32,
        color_mode: str = "rgb",
        validation_split: float = 0.2,
        seed: int = 42
    ):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Root directory containing the dataset
            target_size: Target image dimensions
            batch_size: Batch size for training
            color_mode: 'rgb' or 'grayscale'
            validation_split: Fraction of data for validation
            seed: Random seed for reproducibility
        """
        self.data_dir = data_dir
        self.target_size = target_size
        self.batch_size = batch_size
        self.color_mode = color_mode
        self.validation_split = validation_split
        self.seed = seed
        
        # Will be set after loading data
        self.class_names = None
        self.num_classes = None
        self.class_weights = None
        
    def create_augmentation_generator(
        self,
        augmentation_config: Optional[Dict] = None
    ) -> ImageDataGenerator:
        """
        Create an ImageDataGenerator with augmentation for training.
        
        Data augmentation is crucial for medical imaging:
        - Increases effective dataset size
        - Reduces overfitting
        - Improves model generalization
        
        Args:
            augmentation_config: Dictionary of augmentation parameters
            
        Returns:
            Configured ImageDataGenerator
        """
        if augmentation_config is None:
            augmentation_config = {
                "rotation_range": 15,          # Slight rotations
                "width_shift_range": 0.1,      # Horizontal shift
                "height_shift_range": 0.1,     # Vertical shift
                "shear_range": 0.1,            # Shearing
                "zoom_range": 0.1,             # Zoom in/out
                "horizontal_flip": True,       # Mirror horizontally
                "vertical_flip": False,        # Usually not for medical
                "fill_mode": "nearest",        # Fill empty pixels
                "brightness_range": [0.9, 1.1] # Slight brightness changes
            }
        
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            **augmentation_config,
            validation_split=self.validation_split
        )
        
        return train_datagen
    
    def create_validation_generator(self) -> ImageDataGenerator:
        """
        Create an ImageDataGenerator for validation (no augmentation).
        
        Returns:
            ImageDataGenerator with only rescaling
        """
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=self.validation_split
        )
        return val_datagen
    
    def create_generators_from_directory(
        self,
        train_dir: Optional[str] = None,
        val_dir: Optional[str] = None,
        augmentation_config: Optional[Dict] = None
    ) -> Tuple[tf.keras.preprocessing.image.DirectoryIterator, 
               tf.keras.preprocessing.image.DirectoryIterator]:
        """
        Create train and validation generators from directory structure.
        
        Expected directory structure:
        data_dir/
            train/
                class1/
                    img1.jpg
                    img2.jpg
                class2/
                    img3.jpg
                    img4.jpg
            val/ (optional)
                class1/
                class2/
        
        Args:
            train_dir: Training data directory (default: data_dir/train)
            val_dir: Validation data directory (default: data_dir/val)
            augmentation_config: Augmentation parameters
            
        Returns:
            Tuple of (train_generator, validation_generator)
        """
        # Determine directories
        if train_dir is None:
            train_dir = os.path.join(self.data_dir, "train")
        
        if val_dir is None:
            val_dir = os.path.join(self.data_dir, "val")
            use_validation_split = not os.path.exists(val_dir)
        else:
            use_validation_split = False
        
        # Create data generators
        train_datagen = self.create_augmentation_generator(augmentation_config)
        
        if use_validation_split:
            # Use subset parameter for splitting
            train_generator = train_datagen.flow_from_directory(
                train_dir,
                target_size=self.target_size,
                batch_size=self.batch_size,
                color_mode=self.color_mode,
                class_mode="binary" if self._get_num_classes(train_dir) == 2 else "categorical",
                subset="training",
                seed=self.seed,
                shuffle=True
            )
            
            val_generator = train_datagen.flow_from_directory(
                train_dir,
                target_size=self.target_size,
                batch_size=self.batch_size,
                color_mode=self.color_mode,
                class_mode="binary" if self._get_num_classes(train_dir) == 2 else "categorical",
                subset="validation",
                seed=self.seed,
                shuffle=False
            )
        else:
            # Separate directories
            val_datagen = self.create_validation_generator()
            
            train_generator = train_datagen.flow_from_directory(
                train_dir,
                target_size=self.target_size,
                batch_size=self.batch_size,
                color_mode=self.color_mode,
                class_mode="binary" if self._get_num_classes(train_dir) == 2 else "categorical",
                seed=self.seed,
                shuffle=True
            )
            
            val_generator = val_datagen.flow_from_directory(
                val_dir,
                target_size=self.target_size,
                batch_size=self.batch_size,
                color_mode=self.color_mode,
                class_mode="binary" if self._get_num_classes(val_dir) == 2 else "categorical",
                seed=self.seed,
                shuffle=False
            )
        
        # Store class information
        self.class_names = list(train_generator.class_indices.keys())
        self.num_classes = len(self.class_names)
        
        # Compute class weights
        self._compute_class_weights(train_generator)
        
        print(f"\n{'='*50}")
        print("Dataset Summary")
        print(f"{'='*50}")
        print(f"Training samples: {train_generator.samples}")
        print(f"Validation samples: {val_generator.samples}")
        print(f"Classes: {self.class_names}")
        print(f"Batch size: {self.batch_size}")
        print(f"Image size: {self.target_size}")
        print(f"{'='*50}\n")
        
        return train_generator, val_generator
    
    def _get_num_classes(self, directory: str) -> int:
        """Count number of class subdirectories."""
        return len([d for d in os.listdir(directory) 
                   if os.path.isdir(os.path.join(directory, d))])
    
    def _compute_class_weights(self, generator) -> Dict:
        """
        Compute class weights to handle imbalanced datasets.
        
        Medical datasets are often imbalanced (more normal than diseased).
        Class weights help the model pay more attention to minority classes.
        
        Args:
            generator: Data generator with labels
            
        Returns:
            Dictionary of class weights
        """
        # Get all labels from generator
        labels = generator.classes
        unique_classes = np.unique(labels)
        
        # Compute balanced weights
        weights = compute_class_weight(
            class_weight="balanced",
            classes=unique_classes,
            y=labels
        )
        
        self.class_weights = dict(zip(unique_classes, weights))
        
        print("Class distribution:")
        for cls_idx, cls_name in enumerate(self.class_names):
            count = np.sum(labels == cls_idx)
            weight = self.class_weights[cls_idx]
            print(f"  {cls_name}: {count} samples (weight: {weight:.3f})")
        
        return self.class_weights
    
    def create_tf_dataset(
        self,
        image_paths: List[str],
        labels: List[int],
        augment: bool = False,
        cache: bool = True
    ) -> tf.data.Dataset:
        """
        Create an optimized TensorFlow Dataset pipeline.
        
        tf.data.Dataset provides:
        - Parallel loading and preprocessing
        - Prefetching for GPU utilization
        - Memory efficiency
        
        Args:
            image_paths: List of image file paths
            labels: List of corresponding labels
            augment: Whether to apply augmentation
            cache: Whether to cache the dataset
            
        Returns:
            tf.data.Dataset object
        """
        # Create dataset from paths and labels
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
        
        # Define preprocessing function
        def load_and_preprocess(path, label):
            # Load image
            image = tf.io.read_file(path)
            image = tf.image.decode_jpeg(image, channels=3)
            image = tf.image.resize(image, self.target_size)
            image = image / 255.0
            return image, label
        
        # Define augmentation function
        def augment_image(image, label):
            image = tf.image.random_flip_left_right(image)
            image = tf.image.random_brightness(image, 0.1)
            image = tf.image.random_contrast(image, 0.9, 1.1)
            return image, label
        
        # Build pipeline
        AUTOTUNE = tf.data.AUTOTUNE
        
        dataset = dataset.map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
        
        if cache:
            dataset = dataset.cache()
        
        if augment:
            dataset = dataset.map(augment_image, num_parallel_calls=AUTOTUNE)
        
        dataset = dataset.shuffle(buffer_size=1000)
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(AUTOTUNE)
        
        return dataset


def download_sample_dataset(dataset_name: str = "chest_xray") -> str:
    """
    Provide instructions for downloading popular medical imaging datasets.
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        Instructions string
    """
    datasets = {
        "chest_xray": {
            "name": "Chest X-Ray Images (Pneumonia)",
            "source": "Kaggle",
            "url": "https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia",
            "size": "~2 GB",
            "classes": ["NORMAL", "PNEUMONIA"],
            "instructions": """
            1. Go to https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
            2. Click 'Download' (requires Kaggle account)
            3. Extract to: data/chest_xray/
            4. Structure should be:
               data/chest_xray/
                   train/
                       NORMAL/
                       PNEUMONIA/
                   test/
                       NORMAL/
                       PNEUMONIA/
                   val/
                       NORMAL/
                       PNEUMONIA/
            """
        },
        "brain_mri": {
            "name": "Brain MRI Images for Tumor Detection",
            "source": "Kaggle",
            "url": "https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection",
            "size": "~15 MB",
            "classes": ["no", "yes"],
            "instructions": """
            1. Go to https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection
            2. Download and extract to: data/brain_mri/
            3. Organize into train/val folders
            """
        },
        "retinal": {
            "name": "Diabetic Retinopathy Detection",
            "source": "Kaggle",
            "url": "https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-gaussian-filtered",
            "size": "~1.5 GB",
            "classes": ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"],
            "instructions": """
            1. Go to the Kaggle URL above
            2. Download and extract to: data/retinal/
            3. Multi-class classification (5 severity levels)
            """
        },
        "ct_scan": {
            "name": "COVID-19 CT Scan Dataset",
            "source": "Kaggle",
            "url": "https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset",
            "size": "~1 GB",
            "classes": ["COVID", "non-COVID"],
            "instructions": """
            1. Go to https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset
            2. Click 'Download' (requires Kaggle account)
            3. Extract to: data/ct_scan/
            4. Structure should be:
               data/ct_scan/
                   train/
                       COVID/
                       non-COVID/
                   test/
                       COVID/
                       non-COVID/
            
            Alternative: Lung CT Dataset
            URL: https://www.kaggle.com/datasets/mohamedhany/chest-ctscan-images
            Classes: Adenocarcinoma, Large cell carcinoma, Normal, Squamous cell carcinoma
            """
        },
        "dermoscopy": {
            "name": "Skin Lesion Classification (HAM10000)",
            "source": "Kaggle",
            "url": "https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000",
            "size": "~2.5 GB",
            "classes": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
            "class_names": {
                "akiec": "Actinic Keratoses (pre-cancerous)",
                "bcc": "Basal Cell Carcinoma",
                "bkl": "Benign Keratosis",
                "df": "Dermatofibroma",
                "mel": "Melanoma",
                "nv": "Melanocytic Nevi (normal mole)",
                "vasc": "Vascular Lesions"
            },
            "instructions": """
            1. Go to https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
            2. Click 'Download' (requires Kaggle account)
            3. Extract to: data/dermoscopy/
            4. This dataset includes CSV with metadata
            5. Structure should be:
               data/dermoscopy/
                   train/
                       akiec/
                       bcc/
                       bkl/
                       df/
                       mel/
                       nv/
                       vasc/
                   test/
                       (same structure)
            
            Note: 7-class classification for skin lesion types
            """
        }
    }
    
    if dataset_name not in datasets:
        print(f"Dataset '{dataset_name}' not found.")
        print(f"Available datasets: {list(datasets.keys())}")
        return ""
    
    info = datasets[dataset_name]
    
    print(f"\n{'='*60}")
    print(f"Dataset: {info['name']}")
    print(f"{'='*60}")
    print(f"Source: {info['source']}")
    print(f"URL: {info['url']}")
    print(f"Size: {info['size']}")
    print(f"Classes: {info['classes']}")
    print(f"\nDownload Instructions:{info['instructions']}")
    print(f"{'='*60}\n")
    
    return info['url']


if __name__ == "__main__":
    print("Medical Image Data Loader")
    print("=" * 50)
    
    # Show available datasets
    print("\nAvailable datasets for download:")
    for dataset in ["chest_xray", "brain_mri", "retinal", "ct_scan", "dermoscopy"]:
        download_sample_dataset(dataset)
