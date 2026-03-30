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
    # ========================================================================
    # CHEST X-RAY DATASETS
    # ========================================================================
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
    "chest_xray_pneumonia": {
        "name": "Chest X-Ray Pneumonia (Kermany)",
        "url": "https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia",
        "classes": ["NORMAL", "PNEUMONIA"],
        "description": "5,863 validated chest X-Ray images",
        "modality": "xray",
        "classification": "binary"
    },
    "vinbigdata_chest_xray": {
        "name": "VinBigData Chest X-Ray Abnormalities Detection",
        "url": "https://www.kaggle.com/c/vinbigdata-chest-xray-abnormalities-detection",
        "classes": ["No Finding", "Aortic Enlargement", "Atelectasis", "Calcification",
                   "Cardiomegaly", "Consolidation", "ILD", "Infiltration", "Lung Opacity",
                   "Nodule/Mass", "Pleural Effusion", "Pleural Thickening", "Pneumothorax",
                   "Pulmonary Fibrosis"],
        "description": "18,000 chest X-ray images with 14 types of thoracic abnormalities",
        "modality": "xray",
        "classification": "multiclass"
    },
    "tuberculosis_chest_xray": {
        "name": "Tuberculosis Chest X-Ray Dataset",
        "url": "https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset",
        "classes": ["Normal", "Tuberculosis"],
        "description": "4,200 chest X-ray images for TB detection",
        "modality": "xray",
        "classification": "binary"
    },
    
    # ========================================================================
    # BRAIN MRI DATASETS
    # ========================================================================
    "brain_mri_tumor": {
        "name": "Brain MRI Tumor Detection",
        "url": "https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection",
        "classes": ["No Tumor", "Tumor"],
        "description": "Brain MRI images for tumor detection",
        "modality": "mri",
        "classification": "binary"
    },
    "brain_tumor_classification": {
        "name": "Brain Tumor Classification (MRI)",
        "url": "https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri",
        "classes": ["Glioma", "Meningioma", "No Tumor", "Pituitary"],
        "description": "7,023 brain MRI images with 4-class classification",
        "modality": "mri",
        "classification": "multiclass"
    },
    "brain_tumor_mri_dataset": {
        "name": "Brain Tumor MRI Dataset",
        "url": "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset",
        "classes": ["Glioma", "Meningioma", "No Tumor", "Pituitary"],
        "description": "Large brain tumor MRI dataset with 7,023 images",
        "modality": "mri",
        "classification": "multiclass"
    },
    "alzheimer_mri": {
        "name": "Alzheimer's Disease MRI Dataset",
        "url": "https://www.kaggle.com/datasets/tourist55/alzheimers-dataset-4-class-of-images",
        "classes": ["Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented"],
        "description": "6,400 MRI images for Alzheimer's disease classification",
        "modality": "mri",
        "classification": "multiclass"
    },
    
    # ========================================================================
    # CT SCAN DATASETS
    # ========================================================================
    "covid19_ct_scan": {
        "name": "COVID-19 CT Scan Dataset",
        "url": "https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset",
        "classes": ["COVID", "Non-COVID"],
        "description": "2,482 CT scan images for COVID-19 detection",
        "modality": "ct_scan",
        "classification": "binary"
    },
    "lung_ct_cancer": {
        "name": "Chest CT-Scan Images (Lung Cancer)",
        "url": "https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images",
        "classes": ["Adenocarcinoma", "Large Cell Carcinoma", "Normal", "Squamous Cell Carcinoma"],
        "description": "1,000+ CT scan images for lung cancer classification",
        "modality": "ct_scan",
        "classification": "multiclass"
    },
    "ircad_liver_ct": {
        "name": "3D-IRCADb Liver CT Dataset",
        "url": "https://www.kaggle.com/datasets/prathameshsalunke/ircad-dataset",
        "classes": ["Liver", "Tumor", "Portal Vein", "Hepatic Veins"],
        "description": "3D CT scans for liver and tumor segmentation",
        "modality": "ct_scan",
        "classification": "segmentation"
    },
    "kidney_ct_scan": {
        "name": "CT Kidney Dataset (Normal-Cyst-Tumor-Stone)",
        "url": "https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone",
        "classes": ["Normal", "Cyst", "Tumor", "Stone"],
        "description": "12,446 CT images for kidney disease classification",
        "modality": "ct_scan",
        "classification": "multiclass"
    },
    "head_ct_hemorrhage": {
        "name": "Head CT Hemorrhage Detection",
        "url": "https://www.kaggle.com/datasets/felipekitamura/head-ct-hemorrhage",
        "classes": ["Normal", "Hemorrhage"],
        "description": "Head CT images for intracranial hemorrhage detection",
        "modality": "ct_scan",
        "classification": "binary"
    },
    
    # ========================================================================
    # RETINAL/FUNDUS DATASETS
    # ========================================================================
    "diabetic_retinopathy": {
        "name": "Diabetic Retinopathy Detection",
        "url": "https://www.kaggle.com/c/diabetic-retinopathy-detection",
        "classes": ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"],
        "description": "High-resolution retinal fundus photographs",
        "modality": "retinal_fundus",
        "classification": "multiclass"
    },
    "diabetic_retinopathy_224": {
        "name": "Diabetic Retinopathy 224x224 Gaussian Filtered",
        "url": "https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-gaussian-filtered",
        "classes": ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"],
        "description": "Pre-processed 224x224 retinal images with Gaussian filtering",
        "modality": "retinal_fundus",
        "classification": "multiclass"
    },
    "aptos_blindness": {
        "name": "APTOS 2019 Blindness Detection",
        "url": "https://www.kaggle.com/c/aptos2019-blindness-detection",
        "classes": ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"],
        "description": "3,662 retinal images for diabetic retinopathy severity grading",
        "modality": "retinal_fundus",
        "classification": "multiclass"
    },
    "glaucoma_detection": {
        "name": "Glaucoma Detection Dataset",
        "url": "https://www.kaggle.com/datasets/sshikamaru/glaucoma-detection",
        "classes": ["Normal", "Glaucoma"],
        "description": "Retinal fundus images for glaucoma detection",
        "modality": "retinal_fundus",
        "classification": "binary"
    },
    "ocular_disease_recognition": {
        "name": "Ocular Disease Recognition (ODIR)",
        "url": "https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k",
        "classes": ["Normal", "Diabetes", "Glaucoma", "Cataract", "AMD", "Hypertension", "Myopia", "Other"],
        "description": "5,000 fundus images covering 8 ocular conditions",
        "modality": "retinal_fundus",
        "classification": "multiclass"
    },
    "retinal_oct": {
        "name": "Retinal OCT Images",
        "url": "https://www.kaggle.com/datasets/paultimothymooney/kermany2018",
        "classes": ["CNV", "DME", "DRUSEN", "NORMAL"],
        "description": "84,495 retinal OCT images for disease classification",
        "modality": "retinal_oct",
        "classification": "multiclass"
    },
    
    # ========================================================================
    # DERMOSCOPY / SKIN DATASETS
    # ========================================================================
    "skin_cancer_ham10000": {
        "name": "Skin Cancer MNIST HAM10000",
        "url": "https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000",
        "classes": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
        "class_names": {
            "akiec": "Actinic Keratoses (pre-cancerous)",
            "bcc": "Basal Cell Carcinoma",
            "bkl": "Benign Keratosis",
            "df": "Dermatofibroma",
            "mel": "Melanoma",
            "nv": "Melanocytic Nevi (mole)",
            "vasc": "Vascular Lesions"
        },
        "description": "10,015 dermoscopic images of 7 skin lesion types",
        "modality": "dermoscopy",
        "classification": "multiclass"
    },
    "isic_skin_cancer": {
        "name": "ISIC Skin Cancer Detection",
        "url": "https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic",
        "classes": ["Melanoma", "Melanocytic Nevus", "Basal Cell Carcinoma", 
                   "Actinic Keratosis", "Benign Keratosis", "Dermatofibroma",
                   "Vascular Lesion", "Squamous Cell Carcinoma", "None"],
        "description": "ISIC archive skin lesion images for cancer detection",
        "modality": "dermoscopy",
        "classification": "multiclass"
    },
    "skin_lesion_binary": {
        "name": "Skin Lesion Binary Classification",
        "url": "https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign",
        "classes": ["Benign", "Malignant"],
        "description": "Binary skin cancer classification dataset",
        "modality": "dermoscopy",
        "classification": "binary"
    },
    "dermnet_skin_disease": {
        "name": "DermNet Skin Disease Dataset",
        "url": "https://www.kaggle.com/datasets/shubhamgoel27/dermnet",
        "classes": ["Acne", "Eczema", "Psoriasis", "Tinea", "Vitiligo", "Warts", 
                   "Melanoma", "Basal Cell Carcinoma", "And more..."],
        "description": "19,500 images covering 23 skin disease categories",
        "modality": "dermoscopy",
        "classification": "multiclass"
    },
    
    # ========================================================================
    # BONE / MUSCULOSKELETAL X-RAY DATASETS
    # ========================================================================
    "mura": {
        "name": "MURA - Musculoskeletal Radiographs",
        "url": "https://stanfordmlgroup.github.io/competitions/mura/",
        "classes": ["Normal", "Abnormal"],
        "description": "40,561 musculoskeletal radiographs from 14,863 studies",
        "modality": "xray",
        "classification": "binary"
    },
    "bone_fracture_xray": {
        "name": "Bone Fracture Multi-Region X-Ray",
        "url": "https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data",
        "classes": ["Fractured", "Normal"],
        "description": "X-ray images of multiple bone regions for fracture detection",
        "modality": "xray",
        "classification": "binary"
    },
    "bone_fracture_detection": {
        "name": "Bone Fracture Detection Dataset",
        "url": "https://www.kaggle.com/datasets/pkdarabi/bone-fracture-detection-computer-vision-project",
        "classes": ["Elbow Positive", "Finger Positive", "Forearm Positive", 
                   "Hand Positive", "Humerus Positive", "Shoulder Positive", "Wrist Positive"],
        "description": "Multi-region bone fracture detection with localization",
        "modality": "xray",
        "classification": "multiclass"
    },
    "knee_osteoarthritis": {
        "name": "Knee Osteoarthritis Dataset",
        "url": "https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity",
        "classes": ["Normal", "Doubtful", "Mild", "Moderate", "Severe"],
        "description": "Knee X-rays with KL grading for osteoarthritis severity",
        "modality": "xray",
        "classification": "multiclass"
    },
    
    # ========================================================================
    # HISTOPATHOLOGY DATASETS
    # ========================================================================
    "histopathology_breast": {
        "name": "Breast Histopathology Images",
        "url": "https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images",
        "classes": ["Benign", "Malignant"],
        "description": "277,524 patches from 162 whole mount slide images",
        "modality": "histopathology",
        "classification": "binary"
    },
    "breakhis_breast_cancer": {
        "name": "BreakHis Breast Cancer Histopathological",
        "url": "https://www.kaggle.com/datasets/ambarish/breakhis",
        "classes": ["Benign", "Malignant"],
        "subclasses": ["Adenosis", "Fibroadenoma", "Phyllodes Tumor", "Tubular Adenoma",
                      "Ductal Carcinoma", "Lobular Carcinoma", "Mucinous Carcinoma", "Papillary Carcinoma"],
        "description": "9,109 microscopic images at multiple magnifications",
        "modality": "histopathology",
        "classification": "binary"
    },
    "colon_cancer_histopathology": {
        "name": "Colon Cancer Histopathology",
        "url": "https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images",
        "classes": ["Colon Adenocarcinoma", "Colon Benign Tissue", 
                   "Lung Adenocarcinoma", "Lung Benign Tissue", "Lung Squamous Cell Carcinoma"],
        "description": "25,000 histopathological images of lung and colon",
        "modality": "histopathology",
        "classification": "multiclass"
    },
    
    # ========================================================================
    # ULTRASOUND DATASETS
    # ========================================================================
    "breast_ultrasound": {
        "name": "Breast Ultrasound Images Dataset",
        "url": "https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset",
        "classes": ["Normal", "Benign", "Malignant"],
        "description": "780 breast ultrasound images from 600 patients",
        "modality": "ultrasound",
        "classification": "multiclass"
    },
    "fetal_ultrasound": {
        "name": "Fetal Head Ultrasound Dataset",
        "url": "https://www.kaggle.com/datasets/ashishsainindia/fetal-head-measurement",
        "classes": ["Brain", "Abdomen", "Femur"],
        "description": "Fetal ultrasound images for anatomy classification",
        "modality": "ultrasound",
        "classification": "multiclass"
    },
    "thyroid_ultrasound": {
        "name": "Thyroid Ultrasound Images",
        "url": "https://www.kaggle.com/datasets/dasmehdixtr/ddti-thyroid-ultrasound-images",
        "classes": ["Benign", "Malignant"],
        "description": "Thyroid nodule ultrasound images for cancer detection",
        "modality": "ultrasound",
        "classification": "binary"
    },
    
    # ========================================================================
    # MAMMOGRAPHY DATASETS
    # ========================================================================
    "cbis_ddsm_mammography": {
        "name": "CBIS-DDSM Mammography Dataset",
        "url": "https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset",
        "classes": ["Benign", "Malignant"],
        "description": "Curated Breast Imaging Subset of DDSM mammograms",
        "modality": "mammography",
        "classification": "binary"
    },
    "inbreast_mammography": {
        "name": "INbreast Mammography Dataset",
        "url": "https://www.kaggle.com/datasets/ramanathansp20/inbreast-dataset",
        "classes": ["Normal", "Benign", "Malignant"],
        "description": "High-quality mammography images with annotations",
        "modality": "mammography",
        "classification": "multiclass"
    },
    "vindr_mammo": {
        "name": "VinDr-Mammo Dataset",
        "url": "https://www.kaggle.com/datasets/cjinny/vindr-mammo",
        "classes": ["BI-RADS 1", "BI-RADS 2", "BI-RADS 3", "BI-RADS 4", "BI-RADS 5"],
        "description": "5,000 mammography exams with BI-RADS assessment",
        "modality": "mammography",
        "classification": "multiclass"
    },
    
    # ========================================================================
    # DENTAL X-RAY DATASETS
    # ========================================================================
    "dental_xray": {
        "name": "Dental X-Ray Dataset",
        "url": "https://www.kaggle.com/datasets/pushpakhinglaspure/dental-xray-images",
        "classes": ["Cavity", "Fillings", "Implant", "Normal"],
        "description": "Dental panoramic X-ray images for dental condition detection",
        "modality": "xray",
        "classification": "multiclass"
    },
    "teeth_segmentation": {
        "name": "Teeth Segmentation Dataset",
        "url": "https://www.kaggle.com/datasets/humansintheloop/teeth-segmentation-on-dental-xray-images",
        "classes": ["Teeth", "Background"],
        "description": "Dental X-rays with teeth segmentation masks",
        "modality": "xray",
        "classification": "segmentation"
    },
    
    # ========================================================================
    # GENERAL / MULTI-ORGAN DATASETS
    # ========================================================================
    "medmnist": {
        "name": "MedMNIST Collection",
        "url": "https://www.kaggle.com/datasets/andrewmvd/medical-mnist",
        "classes": ["Various per subset"],
        "description": "Standardized biomedical images across 12 datasets (28x28)",
        "modality": "mixed",
        "classification": "multiclass"
    },
    "chexpert": {
        "name": "CheXpert Dataset",
        "url": "https://stanfordmlgroup.github.io/competitions/chexpert/",
        "classes": ["No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", 
                   "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", 
                   "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", 
                   "Pleural Other", "Fracture", "Support Devices"],
        "description": "224,316 chest radiographs from 65,240 patients",
        "modality": "xray",
        "classification": "multiclass"
    },
    "mimic_cxr": {
        "name": "MIMIC-CXR Database",
        "url": "https://physionet.org/content/mimic-cxr/2.0.0/",
        "classes": ["Multiple chest findings"],
        "description": "377,110 chest X-rays from 65,379 patients (requires credentialing)",
        "modality": "xray",
        "classification": "multiclass"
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
# MONGODB DATABASE SETTINGS
# ============================================================================
MONGODB_CONFIG = {
    # MongoDB Connection Settings
    "host": "localhost",
    "port": 27017,
    "database": "medvision_ai",
    
    # MongoDB Atlas Cloud Connection (Optional - for production)
    # Replace with your MongoDB Atlas connection string
    "atlas_uri": os.getenv("MONGODB_ATLAS_URI", "mongodb://localhost:27017/"),
    
    # Use local or cloud
    "use_atlas": False,  # Set to True to use MongoDB Atlas
    
    # Collections
    "collections": {
        "patients": "patients",
        "analyses": "medical_analyses",
        "images": "medical_images",
        "reports": "medical_reports",
        "users": "users",
        "audit_logs": "audit_logs"
    },
    
    # Connection Options
    "connection_timeout": 5000,
    "server_selection_timeout": 5000,
    "max_pool_size": 50,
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
