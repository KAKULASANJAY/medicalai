"""
Medical Image Analysis and Diagnosis - Configuration Settings
An AI-Powered Clinical Decision Support System

Based on: "Medical Image Analysis and Diagnosis – An AI-Powered Clinical Decision Support System"
For BTech Final Year Project / Resume / Internship / Viva
"""
import os

# ============================================================================
# PROJECT PATHS
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, RESULTS_DIR, REPORTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# ============================================================================
# SUPPORTED MEDICAL IMAGE MODALITIES (As per PDF)
# ============================================================================
MODALITIES = {
    "xray": {
        "name": "X-Ray",
        "description": "Radiographic images for bone and chest analysis",
        "color_mode": "grayscale",
        "applications": ["Pneumonia Detection", "Fracture Detection", "Tuberculosis Screening"]
    },
    "ct_scan": {
        "name": "CT Scan",
        "description": "Computed Tomography for detailed cross-sectional imaging",
        "color_mode": "grayscale",
        "applications": ["Lung Cancer Detection", "COVID-19 Detection", "Organ Analysis"]
    },
    "mri": {
        "name": "MRI",
        "description": "Magnetic Resonance Imaging for soft tissue analysis",
        "color_mode": "grayscale",
        "applications": ["Brain Tumor Detection", "Spinal Cord Analysis", "Cardiac Imaging"]
    },
    "retinal_fundus": {
        "name": "Retinal Fundus",
        "description": "Eye fundus photography for retinal disease detection",
        "color_mode": "rgb",
        "applications": ["Diabetic Retinopathy", "Glaucoma Detection", "Macular Degeneration"]
    },
    "histopathology": {
        "name": "Histopathology",
        "description": "Microscopic tissue images for cancer detection",
        "color_mode": "rgb",
        "applications": ["Breast Cancer Detection", "Skin Cancer Analysis", "Tissue Classification"]
    }
}

# ============================================================================
# IMAGE PREPROCESSING SETTINGS (As per PDF Methodology)
# ============================================================================
IMAGE_CONFIG = {
    "target_size": (224, 224),  # Standard size for CNN architectures
    "color_mode": "rgb",         # 'rgb' or 'grayscale'
    "normalize": True,           # Normalize pixel values to [0, 1]
    
    # Preprocessing techniques from PDF
    "gaussian_filtering": True,      # Noise reduction using Gaussian filter
    "histogram_equalization": True,  # Contrast enhancement
    "clahe": True,                   # Adaptive histogram equalization
    "resizing": True,                # Resize to target size
}

# ============================================================================
# MODEL ARCHITECTURE SETTINGS (As per PDF - CNN Architectures)
# ============================================================================
MODEL_CONFIG = {
    # Supported architectures from PDF: VGG16, ResNet50, DenseNet121, EfficientNet
    "architecture": "resnet50",  # Options: 'custom_cnn', 'vgg16', 'resnet50', 'densenet121', 'efficientnet_b0'
    "input_shape": (224, 224, 3),
    "num_classes": 2,              # Binary (Normal vs Abnormal) or Multi-class
    "dropout_rate": 0.5,
    "use_pretrained": True,        # Transfer Learning with ImageNet weights
    "fine_tuning": True,           # Fine-tune pretrained layers
}

# Classification modes supported
CLASSIFICATION_MODES = {
    "binary": {
        "description": "Normal vs Abnormal classification",
        "num_classes": 2,
        "activation": "sigmoid",
        "loss": "binary_crossentropy"
    },
    "multiclass": {
        "description": "Multi-class disease classification",
        "num_classes": None,  # Set based on dataset
        "activation": "softmax",
        "loss": "categorical_crossentropy"
    }
}

# ============================================================================
# TRAINING SETTINGS
# ============================================================================
TRAINING_CONFIG = {
    "batch_size": 32,
    "epochs": 50,
    "learning_rate": 0.0001,
    "validation_split": 0.2,
    "test_split": 0.1,
    "early_stopping_patience": 10,
    "reduce_lr_patience": 5,
    "reduce_lr_factor": 0.5,
    "min_lr": 1e-7,
    "class_weights": "balanced",  # Handle class imbalance
}

# ============================================================================
# DATA AUGMENTATION SETTINGS
# ============================================================================
AUGMENTATION_CONFIG = {
    "rotation_range": 20,
    "width_shift_range": 0.1,
    "height_shift_range": 0.1,
    "shear_range": 0.1,
    "zoom_range": 0.15,
    "horizontal_flip": True,
    "vertical_flip": False,
    "brightness_range": [0.8, 1.2],
    "fill_mode": "nearest",
}

# ============================================================================
# DATASET CONFIGURATIONS (As per PDF - Aligned Datasets)
# ============================================================================
DATASETS = {
    # Primary datasets mentioned in PDF
    "nih_chest_xray": {
        "name": "NIH Chest X-Ray Dataset",
        "url": "https://www.kaggle.com/datasets/nih-chest-xrays/data",
        "classes": ["No Finding", "Atelectasis", "Cardiomegaly", "Effusion", 
                   "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax",
                   "Consolidation", "Edema", "Emphysema", "Fibrosis", 
                   "Pleural_Thickening", "Hernia"],
        "description": "112,120 frontal-view X-ray images of 30,805 unique patients",
        "modality": "xray",
        "classification": "multiclass"
    },
    "rsna_pneumonia": {
        "name": "RSNA Pneumonia Detection Challenge",
        "url": "https://www.kaggle.com/c/rsna-pneumonia-detection-challenge",
        "classes": ["Normal", "Pneumonia"],
        "description": "Stage 2 dataset with 26,684 training images",
        "modality": "xray",
        "classification": "binary"
    },
    "diabetic_retinopathy": {
        "name": "Diabetic Retinopathy Detection",
        "url": "https://www.kaggle.com/c/diabetic-retinopathy-detection",
        "classes": ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"],
        "description": "High-resolution retinal fundus photographs",
        "modality": "retinal_fundus",
        "classification": "multiclass"
    },
    "mura": {
        "name": "MURA - Musculoskeletal Radiographs",
        "url": "https://stanfordmlgroup.github.io/competitions/mura/",
        "classes": ["Normal", "Abnormal"],
        "description": "40,561 musculoskeletal radiographs from 14,863 studies",
        "modality": "xray",
        "classification": "binary"
    },
    # Additional datasets for comprehensive coverage
    "brain_mri_tumor": {
        "name": "Brain MRI Tumor Detection",
        "url": "https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection",
        "classes": ["No Tumor", "Tumor"],
        "description": "Brain MRI images for tumor detection",
        "modality": "mri",
        "classification": "binary"
    },
    "chest_xray_pneumonia": {
        "name": "Chest X-Ray Pneumonia (Kermany)",
        "url": "https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia",
        "classes": ["NORMAL", "PNEUMONIA"],
        "description": "5,863 validated chest X-Ray images",
        "modality": "xray",
        "classification": "binary"
    },
    "histopathology_breast": {
        "name": "Breast Histopathology Images",
        "url": "https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images",
        "classes": ["Benign", "Malignant"],
        "description": "277,524 patches from 162 whole mount slide images",
        "modality": "histopathology",
        "classification": "binary"
    }
}

# ============================================================================
# EVALUATION SETTINGS (As per PDF - Metrics)
# ============================================================================
EVAL_CONFIG = {
    "threshold": 0.5,  # Classification threshold
    "metrics": ["accuracy", "precision", "recall", "f1_score", "auc_roc", "specificity"],
    "save_confusion_matrix": True,
    "save_roc_curve": True,
    "save_precision_recall_curve": True,
    "save_classification_report": True,
    "generate_gradcam": True,  # Explainability
}

# ============================================================================
# CLINICAL DECISION SUPPORT SETTINGS
# ============================================================================
CLINICAL_CONFIG = {
    "confidence_threshold": {
        "high": 0.85,      # High confidence prediction
        "moderate": 0.65,  # Moderate confidence - recommend review
        "low": 0.5         # Low confidence - manual review required
    },
    "severity_levels": {
        "critical": "Immediate medical attention recommended",
        "high": "Urgent follow-up advised",
        "moderate": "Schedule appointment for further evaluation",
        "low": "Routine monitoring suggested",
        "normal": "No abnormality detected"
    },
    "disclaimer": "This AI system is a Clinical Decision Support Tool. All predictions must be verified by qualified medical professionals. This is NOT a replacement for professional medical diagnosis."
}

# ============================================================================
# DEPLOYMENT SETTINGS
# ============================================================================
DEPLOYMENT_CONFIG = {
    "flask_host": "0.0.0.0",
    "flask_port": 5000,
    "streamlit_port": 8501,
    "max_upload_size_mb": 50,
    "allowed_extensions": [".jpg", ".jpeg", ".png", ".dcm", ".tif", ".tiff"],
    "enable_gpu": True,
    "model_cache": True,
}

# ============================================================================
# LOGGING SETTINGS
# ============================================================================
LOGGING_CONFIG = {
    "log_level": "INFO",
    "log_to_file": True,
    "log_format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "tensorboard": True,
}
