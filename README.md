# 🏥 Medical Image Analysis and Diagnosis - MedVision AI

## An AI-Powered Clinical Decision Support System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-orange.svg)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

🔬 **MedVision AI** - An intelligent clinical decision support system for automated medical image analysis using deep learning. Analyzes X-rays, CT scans, MRI, and other medical imaging modalities to assist healthcare professionals in diagnosis.

> ⚠️ **Clinical Use Disclaimer**: This system is designed to **assist** medical professionals as a decision support tool, NOT to replace professional medical diagnosis.

---

## ✨ Key Features

- 🏥 **Multi-Modal Analysis**: X-Ray, CT, MRI, Dermoscopy, Retinal Scans
- 🤖 **AI-Powered Detection**: Deep learning CNN models with transfer learning
- 📊 **Statistics Dashboard**: Real-time tracking of scans and findings
- 📥 **PDF Report Generation**: Professional medical reports with download
- 🚫 **Medical Image Validation**: Automatic detection of non-medical images
- 💊 **Disease Information**: Detailed explanations of detected conditions
- 🎨 **Beautiful UI**: Modern, accessible interface with high contrast
- 📈 **Visualization**: Grad-CAM heatmaps for explainable AI

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Virtual environment (recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/medical-image-analysis.git
cd medical-image-analysis

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Application

```bash
# Start the Streamlit app
streamlit run app/streamlit_app.py

# App will open at http://localhost:8501
```

---

## 🌐 Deployment (Render / Hugging Face / Streamlit Cloud)

### Model Loading Behavior

- The app always uses **relative model paths** under `models/`.
- If a model file is missing, it can auto-download from a URL using environment variables.

Supported model filenames:
- `models/chest_x-ray_model.keras` or `models/chest_model.h5`
- `models/brain_mri_model.keras` or `models/brain_model.h5`
- `models/ct_scan_model.keras` or `models/ct_model.h5`
- `models/dermoscopy_model.keras` or `models/dermoscopy_model.h5`
- `models/retinal_scan_model.keras` or `models/retinal_model.h5`

### Optional Environment Variables For Auto-Download

Set one URL per modality (Google Drive / Hugging Face / direct file URL):

- `MODEL_URL_CHEST`
- `MODEL_URL_BRAIN`
- `MODEL_URL_CT`
- `MODEL_URL_DERMOSCOPY`
- `MODEL_URL_RETINAL`

Notes:
- Google Drive URLs are supported via `gdown`.
- Direct HTTP/HTTPS file URLs are supported.

### Render (Recommended)

1. Push code to GitHub (including `models/` if possible).
2. In Render, create a new Blueprint/Web Service from the repo.
3. Use the existing `render.yaml` in the project root.
4. Add model URL env variables only if models are not in repository.
5. Deploy and open the generated URL.

### Hugging Face Spaces

1. Create a new Space (Streamlit SDK).
2. Push project files (`app/`, `src/`, `requirements.txt`, optionally `models/`).
3. If models are not uploaded, set `MODEL_URL_*` secrets in Space settings.
4. Launch app and test with sample images.

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [System Architecture](#-system-architecture)
3. [Features](#-features)
4. [Installation](#-installation)
5. [Quick Start](#-quick-start)
6. [Project Structure](#-project-structure)
7. [Datasets](#-datasets)
8. [Model Architectures](#-model-architectures)
9. [Training Guide](#-training-guide)
10. [Deployment](#-deployment)
11. [GitHub Deployment](#-github-deployment)
12. [For BTech/Resume/Viva](#-for-btechresumeviva)

---

## 🎯 Project Overview

### What This Project Does

**MedVision AI** is a comprehensive clinical decision support system that:
- **Analyzes** medical images using state-of-the-art CNN architectures
- **Detects** abnormalities and diseases with AI confidence scoring
- **Validates** uploaded images to ensure they are medical scans
- **Generates** professional PDF reports for clinical documentation
- **Tracks** statistics and analytics for monitoring system usage
- **Explains** predictions using visual attention maps (Grad-CAM)
- **Provides** disease-specific information and recommendations

### Supported Medical Imaging Modalities

| Modality | Use Case | Classification | Status |
|----------|----------|----------------|---------|
| **Chest X-Ray** | Pneumonia, TB, Opacity Detection | Binary/Multi-class | ✅ Active |
| **Brain MRI** | Tumor, Lesion Detection | Binary/Multi-class | ✅ Active |
| **CT Scan** | Lung Cancer, COVID-19 | Binary/Multi-class | ✅ Active |
| **Dermoscopy** | Skin Cancer, Melanoma | Multi-class | ✅ Active |
| **Retinal Scan** | Diabetic Retinopathy | Multi-class (5 levels) | ✅ Active |

### Aligned Datasets

| Dataset | Source | Images | Description |
|---------|--------|--------|-------------|
| **NIH Chest X-Ray** | Kaggle | 112,120 | Frontal-view chest X-rays |
| **RSNA Pneumonia** | Kaggle | 26,684 | Pneumonia detection dataset |
| **Diabetic Retinopathy** | Kaggle | 35,126 | High-resolution retinal images |
| **MURA** | Stanford | 40,561 | Musculoskeletal radiographs |

---
│                      │  │  🔴 HIGH: Urgent follow-up advised          │  │  │
│                      │  │  🟠 MODERATE: Schedule evaluation           │  │  │
│                      │  │  🟢 NORMAL: Continue routine care           │  │  │
│                      │  └─────────────────────────────────────────────┘  │  │
│                      └──────────────────────────────────────────────────┘  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Preprocessing Pipeline (As per PDF Methodology)

```
Raw Medical Image
        │
        ▼
┌───────────────────┐
│  Load Image       │  ← Supports JPEG, PNG, DICOM, TIFF
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Gaussian Filter  │  ← Noise reduction (kernel: 5×5)
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Histogram Eq.    │  ← Contrast enhancement
│  + CLAHE          │  ← Adaptive (clipLimit=2.0, tile=8×8)
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Contrast         │  ← CLAHE (Contrast Limited Adaptive
│  Enhancement      │     Histogram Equalization)
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Resize           │  ← Bilinear/Area interpolation
│  (224 x 224)      │
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Normalize        │  ← Scale to [0, 1]
│  [0, 1]           │
└─────────┬─────────┘
          │
          ▼
    Preprocessed Image
```

#### 2. CNN Architecture (Custom)
```
Input: (224, 224, 3)
        │
        ▼
┌───────────────────────────────────────────┐
│  CONV BLOCK 1                              │
│  Conv2D(32, 3x3) → BN → ReLU → MaxPool    │
│  Output: (112, 112, 32)                    │
└─────────────────────┬─────────────────────┘
                      │
                      ▼
┌───────────────────────────────────────────┐
│  CONV BLOCK 2                              │
│  Conv2D(64, 3x3) → BN → ReLU → MaxPool    │
│  Output: (56, 56, 64)                      │
└─────────────────────┬─────────────────────┘
                      │
                      ▼
┌───────────────────────────────────────────┐
│  CONV BLOCK 3                              │
│  Conv2D(128, 3x3) → BN → ReLU → MaxPool   │
│  Output: (28, 28, 128)                     │
└─────────────────────┬─────────────────────┘
                      │
                      ▼
┌───────────────────────────────────────────┐
│  CONV BLOCK 4                              │
│  Conv2D(256, 3x3) → BN → ReLU → MaxPool   │
│  Output: (14, 14, 256)                     │
└─────────────────────┬─────────────────────┘
                      │
                      ▼
┌───────────────────────────────────────────┐
│  CLASSIFICATION HEAD                       │
│  GlobalAvgPool → Dense(256) → Dropout     │
│  → Dense(128) → Dropout → Softmax         │
└─────────────────────┬─────────────────────┘
                      │
                      ▼
              Output: (num_classes,)
```

---

## ✨ Features

### Core Features
- ✅ **Multi-architecture Support**: Custom CNN, VGG16, ResNet50, EfficientNet, DenseNet
- ✅ **Transfer Learning**: Pre-trained ImageNet weights for faster training
- ✅ **Data Augmentation**: Rotation, shift, zoom, flip for robustness
- ✅ **Class Imbalance Handling**: Automatic class weight computation
- ✅ **Comprehensive Preprocessing**: Noise removal, contrast enhancement, normalization

### Training Features
- ✅ **Automatic Callbacks**: Early stopping, model checkpointing, LR scheduling
- ✅ **TensorBoard Integration**: Real-time training visualization
- ✅ **Fine-tuning Pipeline**: Two-phase training for optimal results
- ✅ **Experiment Tracking**: Automatic logging and result saving

### Evaluation Features
- ✅ **Multiple Metrics**: Accuracy, Precision, Recall, F1-Score, AUC-ROC
- ✅ **Confusion Matrix**: Visual analysis of classification performance
- ✅ **ROC/PR Curves**: Threshold analysis and model comparison
- ✅ **Grad-CAM**: Visual explanations of model predictions

### Deployment Features
- ✅ **Streamlit Web App**: User-friendly interface for image upload and analysis
- ✅ **Flask REST API**: Integration-ready API for other applications
- ✅ **Batch Processing**: Analyze multiple images efficiently

---

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- (Optional) NVIDIA GPU with CUDA for faster training

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/medical-image-analysis.git
cd medical-image-analysis
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation
```bash
python -c "import tensorflow as tf; print(f'TensorFlow: {tf.__version__}')"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
```

---

## 🚀 Quick Start

### Option 1: Train a Model

```bash
# Download a dataset first (see Datasets section)
# Then run training:
python main.py --data_dir data/chest_xray --architecture resnet50 --epochs 50
```

### Option 2: Use Pre-trained Model

```python
from src.predict import MedicalImagePredictor

# Initialize predictor
predictor = MedicalImagePredictor(
    model_path="models/best_model.keras",
    class_names=["Normal", "Pneumonia"]
)

# Make prediction
result = predictor.predict("path/to/xray_image.jpg")
print(f"Prediction: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Option 3: Launch Web Interface

```bash
# Streamlit (user-friendly)
streamlit run app/streamlit_app.py

# Flask API (for integration)
python app/flask_app.py
```

---

## 📁 Project Structure

```
medical-image-analysis/
│
├── 📄 main.py                 # Main training script
├── 📄 config.py               # Configuration settings
├── 📄 requirements.txt        # Python dependencies
├── 📄 README.md               # Project documentation
│
├── 📂 src/                    # Source code
│   ├── __init__.py
│   ├── preprocessing.py       # Image preprocessing pipeline
│   ├── model.py               # CNN model architectures
│   ├── data_loader.py         # Data loading and augmentation
│   ├── train.py               # Training pipeline
│   ├── evaluate.py            # Evaluation metrics and visualization
│   └── predict.py             # Prediction utilities
│
├── 📂 app/                    # Web applications
│   ├── __init__.py
│   ├── streamlit_app.py       # Streamlit web interface
│   └── flask_app.py           # Flask REST API
│
├── 📂 data/                   # Dataset storage
│   ├── chest_xray/
│   │   ├── train/
│   │   │   ├── NORMAL/
│   │   │   └── PNEUMONIA/
│   │   ├── val/
│   │   └── test/
│   └── brain_mri/
│
├── 📂 models/                 # Saved models
│   └── experiment_name_timestamp/
│       ├── best_model.keras
│       ├── final_model.keras
│       ├── history.json
│       └── config.json
│
├── 📂 logs/                   # TensorBoard logs
│
└── 📂 results/                # Evaluation outputs
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── evaluation_results.json
```

---

## 📊 Datasets

### Recommended Datasets

| Dataset | Description | Size | Link |
|---------|-------------|------|------|
| **Chest X-Ray** | Pneumonia detection | ~2 GB | [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) |
| **Brain MRI** | Tumor detection | ~15 MB | [Kaggle](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) |
| **Diabetic Retinopathy** | 5-class classification | ~1.5 GB | [Kaggle](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-gaussian-filtered) |
| **Bone Fracture** | Fracture detection | ~500 MB | [Kaggle](https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data) |

### Dataset Organization

Organize your dataset in this structure:
```
data/your_dataset/
├── train/
│   ├── class1/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── class2/
│       └── ...
├── val/
│   ├── class1/
│   └── class2/
└── test/
    ├── class1/
    └── class2/
```

---

## 🧠 Model Architectures

### Available Architectures

| Architecture | Parameters | Best For | Training Speed |
|-------------|------------|----------|----------------|
| `custom_cnn` | ~2M | Quick experiments | Fast |
| `vgg16` | ~138M | Good baseline | Medium |
| `resnet50` | ~25M | Deep features | Medium |
| `efficientnet_b0` | ~5M | Efficiency + accuracy | Fast |
| `efficientnet_b3` | ~12M | Higher accuracy | Medium |
| `densenet121` | ~8M | Feature reuse | Medium |
| `attention_cnn` | ~3M | Interpretability | Fast |

### Choosing an Architecture

```python
from src.model import MedicalImageCNN, compile_model

# For quick experiments
model = MedicalImageCNN(num_classes=2).build_model("custom_cnn")

# For best accuracy (with pretrained weights)
model = MedicalImageCNN(num_classes=2).build_model(
    "efficientnet_b3",
    use_pretrained=True
)

# For interpretability
model = MedicalImageCNN(num_classes=2).build_model("attention_cnn")
```

---

## 📈 Training Guide

### Basic Training

```bash
python main.py \
    --data_dir data/chest_xray \
    --architecture resnet50 \
    --epochs 50 \
    --batch_size 32 \
    --learning_rate 0.0001
```

### Training with Fine-tuning

```bash
python main.py \
    --data_dir data/chest_xray \
    --architecture efficientnet_b0 \
    --use_pretrained \
    --epochs 30 \
    --fine_tune \
    --fine_tune_epochs 20
```

### Training Pipeline Code

```python
from src.data_loader import MedicalDataLoader
from src.model import MedicalImageCNN, compile_model
from src.train import MedicalImageTrainer

# 1. Load Data
loader = MedicalDataLoader(
    data_dir="data/chest_xray",
    target_size=(224, 224),
    batch_size=32
)
train_gen, val_gen = loader.create_generators_from_directory()

# 2. Build Model
factory = MedicalImageCNN(input_shape=(224, 224, 3), num_classes=2)
model = factory.build_model("resnet50", use_pretrained=True)
model = compile_model(model, learning_rate=0.0001)

# 3. Train
trainer = MedicalImageTrainer(model, "chest_xray_classifier")
history = trainer.train(
    train_gen, 
    val_gen, 
    epochs=50,
    class_weights=loader.class_weights
)

# 4. Visualize
trainer.plot_training_history()
```

---

## 📊 Evaluation Metrics

### Metrics Explained

| Metric | Formula | Medical Interpretation |
|--------|---------|----------------------|
| **Accuracy** | (TP+TN)/(TP+TN+FP+FN) | Overall correctness |
| **Precision** | TP/(TP+FP) | Of predicted diseases, how many are real |
| **Recall/Sensitivity** | TP/(TP+FN) | Of actual diseases, how many are detected |
| **Specificity** | TN/(TN+FP) | Of healthy patients, how many correctly identified |
| **F1-Score** | 2×(P×R)/(P+R) | Balance of precision and recall |
| **AUC-ROC** | Area under ROC | Overall discrimination ability |

### Generating Evaluation Report

```python
from src.evaluate import MedicalModelEvaluator

evaluator = MedicalModelEvaluator(
    model=model,
    class_names=["Normal", "Pneumonia"]
)

# Run evaluation
results = evaluator.evaluate(test_generator)

# Generate full report with visualizations
evaluator.generate_full_report()
```

### Sample Output
```
EVALUATION RESULTS
==================================================

📊 Overall Metrics:
   Accuracy:     0.9231 (92.31%)
   Precision:    0.9156
   Recall:       0.9312
   F1-Score:     0.9233
   AUC-ROC:      0.9678

📋 Per-Class Performance:
--------------------------------------------------
Class                Precision    Recall       F1-Score    
--------------------------------------------------
Normal               0.9412       0.8976       0.9189      
Pneumonia            0.8901       0.9648       0.9259      
--------------------------------------------------
```

---

## 🌐 Deployment

### Option 1: Streamlit Web Application

```bash
streamlit run app/streamlit_app.py
```

Features:
- Upload medical images via drag-and-drop
- Real-time predictions with confidence scores
- Visual probability charts
- Clinical recommendations

### Option 2: Flask REST API

```bash
python app/flask_app.py
```

API Endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/predict` | POST | Classify single image |
| `/predict/batch` | POST | Classify multiple images |
| `/model/info` | GET | Model information |

Example API Usage:

```python
import requests

# Single image prediction
with open("xray.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:5000/predict",
        files={"file": f}
    )
    result = response.json()
    print(result["prediction"])
```

```bash
# Using curl
curl -X POST -F "file=@xray.jpg" http://localhost:5000/predict
```

---

## 🏥 Use Cases

### 1. Pneumonia Detection from Chest X-Rays

```python
# Specific configuration for chest X-rays
predictor = MedicalImagePredictor(
    model_path="models/chest_xray_model.keras",
    class_names=["Normal", "Pneumonia"]
)

result = predictor.predict("chest_xray.jpg")
if result["predicted_class"] == "Pneumonia":
    print(f"⚠️ Pneumonia detected with {result['confidence']:.1%} confidence")
```

### 2. Brain Tumor Detection from MRI

```python
predictor = MedicalImagePredictor(
    model_path="models/brain_mri_model.keras",
    class_names=["No Tumor", "Tumor Detected"]
)

# With Grad-CAM visualization
predictor.predict_with_visualization("brain_mri.jpg")
```

### 3. Diabetic Retinopathy Grading

```python
predictor = MedicalImagePredictor(
    model_path="models/retinal_model.keras",
    class_names=["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
)

result = predictor.predict("retinal_image.jpg")
severity = result["predicted_class"]
```

### 4. Bone Fracture Detection

```python
predictor = MedicalImagePredictor(
    model_path="models/fracture_model.keras",
    class_names=["Normal", "Fractured"]
)

result = predictor.predict("bone_xray.jpg")
```

---

## 📚 API Reference

### MedicalImagePreprocessor

```python
from src.preprocessing import MedicalImagePreprocessor

preprocessor = MedicalImagePreprocessor(
    target_size=(224, 224),
    normalize=True,
    color_mode="rgb",
    apply_noise_removal=True,
    apply_contrast_enhancement=True,
    noise_removal_method="bilateral",  # or "gaussian", "median"
    contrast_method="clahe"  # or "histogram"
)

# Preprocess single image
processed = preprocessor.preprocess("image.jpg")

# Preprocess batch
processed_batch = preprocessor.preprocess_batch(image_paths)
```

### MedicalImageCNN

```python
from src.model import MedicalImageCNN, compile_model

factory = MedicalImageCNN(
    input_shape=(224, 224, 3),
    num_classes=2,
    dropout_rate=0.5
)

# Build model
model = factory.build_model(
    architecture="resnet50",  # or "custom_cnn", "vgg16", etc.
    use_pretrained=True,
    freeze_base=True
)

# Compile
model = compile_model(model, learning_rate=0.0001)
```

### MedicalImageTrainer

```python
from src.train import MedicalImageTrainer

trainer = MedicalImageTrainer(
    model=model,
    experiment_name="my_experiment",
    output_dir="models/"
)

# Train
history = trainer.train(
    train_generator=train_gen,
    val_generator=val_gen,
    epochs=50,
    class_weights=class_weights
)

# Fine-tune
trainer.fine_tune(
    train_generator=train_gen,
    val_generator=val_gen,
    unfreeze_layers=50,
    learning_rate=1e-5,
    epochs=20
)

# Visualize training
trainer.plot_training_history()
```

### MedicalModelEvaluator

```python
from src.evaluate import MedicalModelEvaluator, GradCAM

evaluator = MedicalModelEvaluator(
    model=model,
    class_names=["Normal", "Disease"]
)

# Evaluate
results = evaluator.evaluate(test_generator)

# Visualizations
evaluator.plot_confusion_matrix()
evaluator.plot_roc_curve()
evaluator.plot_precision_recall_curve()

# Grad-CAM
gradcam = GradCAM(model)
heatmap = gradcam.generate_heatmap(image)
gradcam.visualize(image, heatmap)
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- TensorFlow/Keras team for the deep learning framework
- Kaggle community for medical imaging datasets
- Healthcare professionals who provided domain expertise

---

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

<div align="center">
  <p>Built with ❤️ for advancing medical AI</p>
  <p>⭐ Star this repo if you find it helpful!</p>
</div>
