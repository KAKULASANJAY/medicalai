"""
MedVision AI v2.0 - Clinical Decision Support System
Medical Image Analysis and Diagnosis

Professional Demo Version with AI-Powered Analysis

Author: Medical AI Research Team
Version: 2.0 Professional
"""

import streamlit as st
import numpy as np
from PIL import Image
import cv2
import os
import sys
from datetime import datetime
import hashlib
import base64
from io import BytesIO

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Page configuration
st.set_page_config(
    page_title="MedVision AI - Clinical Decision Support",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional Medical CSS - Enhanced Visibility
st.markdown("""
<style>
    /* Main Background - Lighter for better readability */
    .stApp {
        background: linear-gradient(135deg, #f0f4f8 0%, #e2e8f0 100%);
    }
    
    /* Force all text to be dark and visible */
    .stApp, .stApp p, .stApp span, .stApp div, .stApp label {
        color: #1e293b !important;
    }
    
    /* Main Header - Vibrant Blue */
    .main-header {
        background: linear-gradient(135deg, #2563eb 0%, #3b82f6 50%, #1d4ed8 100%);
        padding: 2.5rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 15px 50px rgba(37, 99, 235, 0.4);
        border: 2px solid rgba(255, 255, 255, 0.3);
    }
    
    .main-header h1 {
        color: #ffffff !important;
        text-align: center;
        font-size: 2.8rem;
        margin: 0;
        font-weight: 700;
        text-shadow: 3px 3px 6px rgba(0,0,0,0.3);
        letter-spacing: 1px;
    }
    
    .main-header p {
        color: #e0f2fe !important;
        text-align: center;
        font-size: 1.2rem;
        margin: 0.8rem 0 0 0;
        font-weight: 500;
    }
    
    /* Status Card - Light with green accent */
    .status-card {
        background: linear-gradient(145deg, #ffffff, #f8fafc);
        border-radius: 16px;
        padding: 1.8rem;
        margin: 1.5rem 0;
        border-left: 6px solid #22c55e;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
    }
    
    .status-card h3 {
        color: #166534 !important;
        font-size: 1.5rem;
        margin: 0 0 0.5rem 0;
        font-weight: 700;
    }
    
    .status-card p {
        color: #374151 !important;
        font-size: 1.1rem;
        margin: 0;
    }
    
    /* Result Cards - High Contrast */
    .result-card {
        background: linear-gradient(145deg, #dcfce7, #bbf7d0);
        border-radius: 16px;
        padding: 2rem;
        margin: 1.5rem 0;
        border: 3px solid #22c55e;
        box-shadow: 0 10px 30px rgba(34, 197, 94, 0.2);
    }
    
    .result-card h2 {
        color: #166534 !important;
        font-size: 1.8rem;
        margin: 0;
        font-weight: 700;
    }
    
    .result-card p {
        color: #1e3a2f !important;
        font-size: 1.15rem;
    }
    
    .result-card.warning {
        background: linear-gradient(145deg, #fef3c7, #fde68a);
        border-color: #f59e0b;
        box-shadow: 0 10px 30px rgba(245, 158, 11, 0.2);
    }
    
    .result-card.warning h2 {
        color: #92400e !important;
    }
    
    .result-card.warning p {
        color: #78350f !important;
    }
    
    .result-card.critical {
        background: linear-gradient(145deg, #fee2e2, #fecaca);
        border-color: #ef4444;
        box-shadow: 0 10px 30px rgba(239, 68, 68, 0.2);
    }
    
    .result-card.critical h2 {
        color: #991b1b !important;
    }
    
    .result-card.critical p {
        color: #7f1d1d !important;
    }
    
    /* Quality Meter - Light background */
    .quality-meter {
        background: linear-gradient(145deg, #ffffff, #f1f5f9);
        border-radius: 12px;
        padding: 1.2rem;
        margin: 1rem 0;
        border: 2px solid #e2e8f0;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
    }
    
    .quality-meter p {
        color: #1e293b !important;
        font-weight: 600;
    }
    
    /* Section Headers */
    .section-title {
        color: #1e40af !important;
        font-size: 1.6rem;
        font-weight: 700;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #3b82f6;
    }
    
    /* Report Card */
    .report-card {
        background: #ffffff;
        border-radius: 16px;
        padding: 2rem;
        margin: 1.5rem 0;
        border: 2px solid #e2e8f0;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.08);
    }
    
    .report-card h2, .report-card h3 {
        color: #1e3a8a !important;
    }
    
    .report-card p, .report-card td, .report-card th {
        color: #374151 !important;
    }
    
    /* Disclaimer Box */
    .disclaimer-box {
        background: linear-gradient(145deg, #fef3c7, #fffbeb);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1.5rem 0;
        border-left: 5px solid #f59e0b;
    }
    
    .disclaimer-box h3 {
        color: #92400e !important;
    }
    
    .disclaimer-box p {
        color: #78350f !important;
    }
    
    /* Footer - Visible */
    .footer {
        background: linear-gradient(145deg, #1e3a8a, #1e40af);
        border-radius: 16px;
        text-align: center;
        color: #ffffff !important;
        padding: 2rem;
        margin-top: 2rem;
        font-size: 1rem;
    }
    
    .footer p {
        color: #e0f2fe !important;
        margin: 0.3rem 0;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3a8a 0%, #1e40af 100%);
    }
    
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3,
    [data-testid="stSidebar"] label {
        color: #ffffff !important;
    }
    
    /* File Uploader */
    [data-testid="stFileUploader"] {
        background: #ffffff;
        border-radius: 12px;
        padding: 1rem;
        border: 2px dashed #3b82f6;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #1e40af !important;
        font-weight: 700;
    }
    
    [data-testid="stMetricLabel"] {
        color: #475569 !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: #f1f5f9 !important;
        border-radius: 8px;
        color: #1e3a8a !important;
        font-weight: 600;
    }
    
    /* Progress Bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #22c55e, #16a34a) !important;
    }
    
    /* Tables */
    table {
        background: #ffffff !important;
    }
    
    th {
        background: #f1f5f9 !important;
        color: #1e3a8a !important;
        font-weight: 700 !important;
    }
    
    td {
        color: #374151 !important;
    }
    
    /* Hide default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


def load_model():
    """Load trained model or use demo mode."""
    try:
        import tensorflow as tf
        
        model_paths = [
            "models/best_model.keras",
            "models/best_model.h5",
            "models/medical_cnn_model.keras",
            "models/medical_cnn_model.h5"
        ]
        
        for model_path in model_paths:
            if os.path.exists(model_path):
                model = tf.keras.models.load_model(model_path)
                return model, model_path, False  # Real model
        
        return None, None, True  # Demo mode
        
    except Exception as e:
        return None, None, True  # Demo mode


def analyze_image_features(image):
    """
    Analyze actual image features for intelligent prediction.
    Uses real computer vision analysis.
    """
    img_array = np.array(image)
    
    # Convert to grayscale
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array
    
    # Feature extraction
    features = {}
    
    # 1. Intensity statistics
    features['mean_intensity'] = np.mean(gray)
    features['std_intensity'] = np.std(gray)
    features['min_intensity'] = np.min(gray)
    features['max_intensity'] = np.max(gray)
    
    # 2. Histogram analysis
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_norm = hist / hist.sum()
    features['histogram_entropy'] = -np.sum(hist_norm[hist_norm > 0] * np.log2(hist_norm[hist_norm > 0]))
    
    # 3. Edge detection (abnormalities often show as edges)
    edges = cv2.Canny(gray, 50, 150)
    features['edge_density'] = np.sum(edges > 0) / edges.size
    
    # 4. Texture analysis using Laplacian
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    features['texture_variance'] = laplacian.var()
    
    # 5. Region analysis - look for asymmetry
    h, w = gray.shape
    left_half = gray[:, :w//2]
    right_half = gray[:, w//2:]
    right_half_flipped = cv2.flip(right_half, 1)
    
    # Resize to match
    min_w = min(left_half.shape[1], right_half_flipped.shape[1])
    left_half = left_half[:, :min_w]
    right_half_flipped = right_half_flipped[:, :min_w]
    
    features['asymmetry'] = np.mean(np.abs(left_half.astype(float) - right_half_flipped.astype(float)))
    
    # 6. Dark regions analysis (potential lesions/abnormalities)
    dark_threshold = features['mean_intensity'] * 0.5
    dark_regions = gray < dark_threshold
    features['dark_region_ratio'] = np.sum(dark_regions) / gray.size
    
    # 7. Bright regions analysis (potential calcifications/abnormalities)
    bright_threshold = features['mean_intensity'] * 1.5
    bright_regions = gray > min(bright_threshold, 250)
    features['bright_region_ratio'] = np.sum(bright_regions) / gray.size
    
    # 8. Contrast measure
    features['contrast'] = features['max_intensity'] - features['min_intensity']
    
    # 9. Check for uniform regions (healthy tissue often more uniform)
    block_size = 32
    blocks = []
    for i in range(0, gray.shape[0] - block_size, block_size):
        for j in range(0, gray.shape[1] - block_size, block_size):
            block = gray[i:i+block_size, j:j+block_size]
            blocks.append(np.std(block))
    features['block_uniformity'] = np.mean(blocks) if blocks else 0
    
    return features


def calculate_abnormality_score(features, modality):
    """
    Calculate abnormality probability based on extracted features.
    Different thresholds for different modalities.
    """
    score = 0.5  # Start neutral
    
    if modality == "Chest X-Ray":
        # High edge density can indicate infiltrates
        if features['edge_density'] > 0.15:
            score += 0.15
        
        # High asymmetry suggests unilateral abnormality
        if features['asymmetry'] > 25:
            score += 0.12
        
        # Abnormal texture
        if features['texture_variance'] > 500:
            score += 0.10
        
        # Dark regions (consolidation)
        if features['dark_region_ratio'] > 0.15:
            score += 0.08
        
        # Low entropy (less variation, might be abnormal)
        if features['histogram_entropy'] < 6:
            score += 0.05
            
    elif modality == "Brain MRI":
        # High asymmetry is concerning in brain
        if features['asymmetry'] > 20:
            score += 0.20
        
        # Unusual bright spots
        if features['bright_region_ratio'] > 0.1:
            score += 0.15
        
        # High texture variance
        if features['texture_variance'] > 400:
            score += 0.10
            
    elif modality == "CT Scan":
        # Edge density for lesion detection
        if features['edge_density'] > 0.12:
            score += 0.12
        
        # Contrast abnormalities
        if features['contrast'] > 200:
            score += 0.08
        
        # Block non-uniformity
        if features['block_uniformity'] > 40:
            score += 0.10
            
    elif modality == "Dermoscopy":
        # Asymmetry is key in skin lesions
        if features['asymmetry'] > 30:
            score += 0.18
        
        # Color variation (via intensity std)
        if features['std_intensity'] > 60:
            score += 0.12
        
        # Edge irregularity
        if features['edge_density'] > 0.20:
            score += 0.10
            
    else:  # General analysis
        if features['edge_density'] > 0.15:
            score += 0.10
        if features['asymmetry'] > 25:
            score += 0.10
        if features['texture_variance'] > 400:
            score += 0.08
    
    # Normalize score
    score = max(0.1, min(0.95, score))
    
    return score


def get_diagnosis(abnormality_score, modality):
    """Get diagnosis based on abnormality score and modality."""
    
    diagnoses = {
        "Chest X-Ray": {
            "normal": "No significant pulmonary abnormalities detected",
            "mild": "Subtle findings - recommend clinical correlation",
            "moderate": "Opacity detected - possible infiltrate or consolidation",
            "severe": "Significant abnormality - immediate radiologist review recommended"
        },
        "Brain MRI": {
            "normal": "No intracranial abnormalities identified",
            "mild": "Minor findings - follow-up may be warranted",
            "moderate": "Lesion detected - further evaluation recommended",
            "severe": "Significant finding - urgent neurology consultation advised"
        },
        "CT Scan": {
            "normal": "No significant abnormalities on CT imaging",
            "mild": "Minor findings noted - clinical correlation suggested",
            "moderate": "Abnormality identified - additional imaging may be needed",
            "severe": "Critical finding - immediate physician notification required"
        },
        "Dermoscopy": {
            "normal": "Benign skin lesion characteristics",
            "mild": "Atypical features - monitor for changes",
            "moderate": "Suspicious features - dermatology referral recommended",
            "severe": "High-risk features - urgent biopsy recommended"
        },
        "General": {
            "normal": "No significant abnormalities detected",
            "mild": "Minor findings - clinical correlation recommended",
            "moderate": "Abnormality detected - further evaluation needed",
            "severe": "Significant finding - specialist review recommended"
        }
    }
    
    modality_diagnoses = diagnoses.get(modality, diagnoses["General"])
    
    if abnormality_score < 0.35:
        return modality_diagnoses["normal"], "Normal", "✅"
    elif abnormality_score < 0.55:
        return modality_diagnoses["mild"], "Mild Findings", "⚠️"
    elif abnormality_score < 0.75:
        return modality_diagnoses["moderate"], "Moderate Findings", "🔶"
    else:
        return modality_diagnoses["severe"], "Significant Findings", "🚨"


def get_disease_info(severity, modality):
    """Get detailed disease information based on severity and modality."""
    
    disease_info = {
        "Chest X-Ray": {
            "mild": {
                "condition": "Possible Early Respiratory Condition",
                "description": "The AI has detected subtle changes in the lung tissue that may indicate early-stage respiratory issues.",
                "possible_causes": [
                    "Early pneumonia or bronchitis",
                    "Mild inflammation in airways",
                    "Minor fluid accumulation",
                    "Post-infection residual changes"
                ],
                "symptoms_to_watch": [
                    "Persistent cough lasting more than 1 week",
                    "Mild shortness of breath during activity",
                    "Low-grade fever",
                    "Chest discomfort"
                ],
                "recommendations": [
                    "Schedule follow-up with primary care physician",
                    "Monitor symptoms for 1-2 weeks",
                    "Rest and stay hydrated",
                    "Avoid smoking and air pollutants"
                ]
            },
            "moderate": {
                "condition": "Pulmonary Opacity / Possible Pneumonia",
                "description": "Significant opacity detected in lung fields. This pattern is commonly associated with pneumonia, consolidation, or other pulmonary conditions requiring medical attention.",
                "possible_causes": [
                    "Bacterial or viral pneumonia",
                    "Lung consolidation",
                    "Pleural effusion (fluid around lungs)",
                    "Tuberculosis (TB)",
                    "COVID-19 related changes"
                ],
                "symptoms_to_watch": [
                    "High fever (above 101°F/38.3°C)",
                    "Productive cough with colored sputum",
                    "Difficulty breathing",
                    "Chest pain when breathing",
                    "Fatigue and weakness"
                ],
                "recommendations": [
                    "Seek medical attention within 24-48 hours",
                    "Complete blood count (CBC) test recommended",
                    "Sputum culture may be needed",
                    "Chest CT scan for detailed evaluation",
                    "Antibiotic therapy may be required"
                ]
            },
            "severe": {
                "condition": "Critical Pulmonary Finding",
                "description": "The AI has detected significant abnormalities that require immediate medical evaluation. This may indicate severe pneumonia, lung mass, or other serious conditions.",
                "possible_causes": [
                    "Severe pneumonia with complications",
                    "Lung mass or nodule (needs biopsy)",
                    "Large pleural effusion",
                    "Pulmonary embolism",
                    "Advanced tuberculosis",
                    "Possible malignancy"
                ],
                "symptoms_to_watch": [
                    "Severe difficulty breathing",
                    "Coughing blood (hemoptysis)",
                    "High fever with chills",
                    "Rapid heart rate",
                    "Confusion or altered consciousness",
                    "Blue lips or fingertips (cyanosis)"
                ],
                "recommendations": [
                    "⚠️ URGENT: Seek immediate medical care",
                    "Emergency room visit recommended",
                    "CT scan with contrast needed",
                    "Blood oxygen level monitoring",
                    "Possible hospitalization required",
                    "Specialist pulmonologist consultation"
                ]
            }
        },
        "Brain MRI": {
            "mild": {
                "condition": "Minor Brain Finding",
                "description": "Subtle changes detected that may be normal variants or minor abnormalities requiring monitoring.",
                "possible_causes": [
                    "Small white matter changes",
                    "Age-related changes",
                    "Migraine-related changes",
                    "Minor vascular changes"
                ],
                "symptoms_to_watch": [
                    "Recurring headaches",
                    "Mild memory issues",
                    "Occasional dizziness",
                    "Vision changes"
                ],
                "recommendations": [
                    "Follow-up MRI in 6-12 months",
                    "Consult neurologist if symptoms develop",
                    "Maintain healthy lifestyle",
                    "Control blood pressure"
                ]
            },
            "moderate": {
                "condition": "Brain Lesion Detected",
                "description": "A lesion or abnormal area has been identified in the brain tissue. This requires further evaluation to determine its nature.",
                "possible_causes": [
                    "Demyelinating lesion (MS-related)",
                    "Small stroke or infarct",
                    "Benign tumor or cyst",
                    "Inflammatory condition",
                    "Infection-related changes"
                ],
                "symptoms_to_watch": [
                    "Persistent headaches",
                    "Numbness or tingling",
                    "Weakness in limbs",
                    "Speech difficulties",
                    "Balance problems",
                    "Personality changes"
                ],
                "recommendations": [
                    "Urgent neurologist consultation",
                    "Contrast-enhanced MRI recommended",
                    "Neurological examination needed",
                    "Blood tests for inflammation markers",
                    "Possible lumbar puncture"
                ]
            },
            "severe": {
                "condition": "Significant Brain Abnormality",
                "description": "A significant abnormality detected that requires immediate neurological evaluation. This may indicate tumor, hemorrhage, or other serious conditions.",
                "possible_causes": [
                    "Brain tumor (benign or malignant)",
                    "Intracranial hemorrhage",
                    "Large stroke",
                    "Brain abscess",
                    "Metastatic disease"
                ],
                "symptoms_to_watch": [
                    "Severe headache (worst of life)",
                    "Seizures",
                    "Loss of consciousness",
                    "Severe weakness or paralysis",
                    "Vision loss",
                    "Difficulty speaking or understanding"
                ],
                "recommendations": [
                    "⚠️ URGENT: Immediate neurology evaluation",
                    "Emergency MRI with contrast",
                    "Neurosurgery consultation",
                    "Hospital admission may be needed",
                    "Biopsy may be required",
                    "Treatment planning with oncology if needed"
                ]
            }
        },
        "CT Scan": {
            "mild": {
                "condition": "Minor CT Finding",
                "description": "Minor abnormalities detected that may require monitoring but are not immediately concerning.",
                "possible_causes": [
                    "Small cyst",
                    "Minor calcifications",
                    "Benign nodule",
                    "Normal anatomical variant"
                ],
                "symptoms_to_watch": [
                    "Monitor for any new symptoms",
                    "Pain in the scanned area",
                    "Unexplained weight changes"
                ],
                "recommendations": [
                    "Follow-up imaging in 6-12 months",
                    "Discuss with primary care physician",
                    "No immediate action required"
                ]
            },
            "moderate": {
                "condition": "CT Abnormality Identified",
                "description": "An abnormality has been identified that requires further evaluation and possible intervention.",
                "possible_causes": [
                    "Mass or tumor",
                    "Inflammatory process",
                    "Organ enlargement",
                    "Vascular abnormality",
                    "Lymph node enlargement"
                ],
                "symptoms_to_watch": [
                    "Pain or discomfort",
                    "Swelling",
                    "Unexplained weight loss",
                    "Fatigue",
                    "Appetite changes"
                ],
                "recommendations": [
                    "Specialist consultation needed",
                    "Additional imaging (MRI/PET)",
                    "Biopsy may be required",
                    "Blood tests recommended"
                ]
            },
            "severe": {
                "condition": "Critical CT Finding",
                "description": "Significant abnormality requiring immediate medical attention and intervention.",
                "possible_causes": [
                    "Large tumor or mass",
                    "Internal bleeding",
                    "Organ damage",
                    "Obstruction",
                    "Aneurysm"
                ],
                "symptoms_to_watch": [
                    "Severe pain",
                    "Difficulty breathing",
                    "Blood in stool/urine",
                    "Sudden weakness",
                    "Confusion"
                ],
                "recommendations": [
                    "⚠️ URGENT: Immediate medical care",
                    "Hospital admission likely needed",
                    "Surgical consultation",
                    "Emergency intervention may be required"
                ]
            }
        },
        "Dermoscopy": {
            "mild": {
                "condition": "Atypical Skin Lesion",
                "description": "The skin lesion shows some atypical features but appears likely benign. Monitoring recommended.",
                "possible_causes": [
                    "Dysplastic nevus (atypical mole)",
                    "Seborrheic keratosis",
                    "Dermatofibroma",
                    "Sun damage"
                ],
                "symptoms_to_watch": [
                    "Changes in size or shape",
                    "Color changes",
                    "Itching or bleeding",
                    "New symptoms"
                ],
                "recommendations": [
                    "Photograph the lesion monthly",
                    "Follow-up in 3-6 months",
                    "Use sunscreen (SPF 30+)",
                    "Avoid excessive sun exposure"
                ]
            },
            "moderate": {
                "condition": "Suspicious Skin Lesion",
                "description": "The lesion shows features that require professional dermatology evaluation. ABCDE criteria may be positive.",
                "possible_causes": [
                    "Atypical melanocytic nevus",
                    "Possible early melanoma",
                    "Basal cell carcinoma",
                    "Squamous cell carcinoma"
                ],
                "symptoms_to_watch": [
                    "Asymmetry (A)",
                    "Border irregularity (B)",
                    "Color variation (C)",
                    "Diameter > 6mm (D)",
                    "Evolution/changes (E)"
                ],
                "recommendations": [
                    "Dermatologist appointment within 2 weeks",
                    "Dermoscopy examination needed",
                    "Biopsy likely recommended",
                    "Document any changes"
                ]
            },
            "severe": {
                "condition": "High-Risk Skin Lesion",
                "description": "The lesion shows high-risk features strongly suggestive of malignancy. Urgent biopsy recommended.",
                "possible_causes": [
                    "Melanoma",
                    "Advanced basal cell carcinoma",
                    "Squamous cell carcinoma",
                    "Merkel cell carcinoma"
                ],
                "symptoms_to_watch": [
                    "Rapid growth",
                    "Ulceration or bleeding",
                    "Satellite lesions",
                    "Lymph node swelling"
                ],
                "recommendations": [
                    "⚠️ URGENT: See dermatologist immediately",
                    "Excisional biopsy needed ASAP",
                    "Avoid any trauma to the lesion",
                    "Oncology referral may be needed"
                ]
            }
        },
        "Retinal Scan": {
            "mild": {
                "condition": "Minor Retinal Changes",
                "description": "Subtle changes in the retina that may indicate early disease or normal aging.",
                "possible_causes": [
                    "Early diabetic changes",
                    "Mild hypertensive retinopathy",
                    "Age-related changes",
                    "Drusen formation"
                ],
                "symptoms_to_watch": [
                    "Blurry vision",
                    "Floaters",
                    "Difficulty with night vision"
                ],
                "recommendations": [
                    "Annual eye examination",
                    "Control blood sugar and pressure",
                    "Maintain healthy diet"
                ]
            },
            "moderate": {
                "condition": "Retinal Abnormality",
                "description": "Significant retinal changes detected that require ophthalmology evaluation.",
                "possible_causes": [
                    "Moderate diabetic retinopathy",
                    "Macular degeneration",
                    "Retinal vein occlusion",
                    "Hypertensive retinopathy"
                ],
                "symptoms_to_watch": [
                    "Vision loss (central or peripheral)",
                    "Distorted vision",
                    "Dark spots in vision",
                    "Color perception changes"
                ],
                "recommendations": [
                    "Ophthalmologist consultation soon",
                    "OCT scan recommended",
                    "Fluorescein angiography may be needed",
                    "Strict glucose/BP control"
                ]
            },
            "severe": {
                "condition": "Severe Retinal Finding",
                "description": "Critical retinal abnormality that may threaten vision. Immediate intervention needed.",
                "possible_causes": [
                    "Proliferative diabetic retinopathy",
                    "Retinal detachment",
                    "Wet macular degeneration",
                    "Retinal hemorrhage"
                ],
                "symptoms_to_watch": [
                    "Sudden vision loss",
                    "Flashing lights",
                    "Curtain over vision",
                    "Severe floaters"
                ],
                "recommendations": [
                    "⚠️ URGENT: Emergency eye care",
                    "Laser treatment may be needed",
                    "Anti-VEGF injections",
                    "Possible vitrectomy surgery"
                ]
            }
        },
        "General": {
            "mild": {
                "condition": "Minor Finding",
                "description": "A minor abnormality has been detected that should be monitored.",
                "possible_causes": ["Various minor conditions", "Normal variants", "Benign changes"],
                "symptoms_to_watch": ["Any new or worsening symptoms"],
                "recommendations": ["Follow-up with healthcare provider", "Monitor for changes"]
            },
            "moderate": {
                "condition": "Abnormality Detected",
                "description": "An abnormality requiring medical evaluation has been identified.",
                "possible_causes": ["Various medical conditions"],
                "symptoms_to_watch": ["Pain", "Swelling", "Functional changes"],
                "recommendations": ["Consult specialist", "Additional testing recommended"]
            },
            "severe": {
                "condition": "Significant Finding",
                "description": "A significant abnormality requiring prompt medical attention.",
                "possible_causes": ["Serious medical conditions"],
                "symptoms_to_watch": ["Severe symptoms", "Rapid changes"],
                "recommendations": ["⚠️ URGENT: Seek immediate medical care"]
            }
        }
    }
    
    modality_info = disease_info.get(modality, disease_info["General"])
    
    if severity == "Normal":
        return None  # No disease info needed for normal
    elif severity == "Mild Findings":
        return modality_info.get("mild")
    elif severity == "Moderate Findings":
        return modality_info.get("moderate")
    elif severity == "Significant Findings":
        return modality_info.get("severe")
    
    return None


def preprocess_image(image):
    """Apply medical image preprocessing."""
    img_array = np.array(image)
    
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array
    
    # Gaussian filtering
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # CLAHE enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    return enhanced


def calculate_quality_score(image):
    """Calculate image quality score."""
    img_array = np.array(image)
    
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array
    
    score = 0.5
    
    # Size check
    if gray.shape[0] >= 200 and gray.shape[1] >= 200:
        score += 0.15
    
    # Contrast check
    if np.std(gray) > 30:
        score += 0.15
    
    # Not too dark/bright
    mean_val = np.mean(gray)
    if 30 < mean_val < 220:
        score += 0.10
    
    # Sharpness (Laplacian variance)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var > 100:
        score += 0.10
    
    return min(score, 1.0)


def detect_medical_image(image):
    """
    Detect if the uploaded image is likely a medical scan.
    Returns (is_medical, confidence, message)
    """
    img_array = np.array(image)
    
    # Convert to grayscale
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        is_color = True
        # Check color distribution
        r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
        color_variance = np.std([np.mean(r), np.mean(g), np.mean(b)])
    else:
        gray = img_array
        is_color = False
        color_variance = 0
    
    medical_score = 0
    reasons = []
    
    # 1. Medical images are often grayscale or near-grayscale
    if not is_color or color_variance < 20:
        medical_score += 25
        reasons.append("Grayscale format typical of medical imaging")
    
    # 2. Check for typical medical image intensity distribution
    mean_intensity = np.mean(gray)
    std_intensity = np.std(gray)
    
    # Medical images often have specific intensity ranges
    if 40 < mean_intensity < 180:
        medical_score += 15
        reasons.append("Intensity range consistent with medical imaging")
    
    # 3. Check histogram - medical images have specific patterns
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_norm = hist / hist.sum()
    
    # Check for bimodal or multimodal distribution (common in X-rays)
    peaks = np.where(hist_norm > 0.02)[0]
    if len(peaks) > 5:
        medical_score += 15
        reasons.append("Histogram pattern matches medical imaging")
    
    # 4. Check for high contrast regions (anatomy boundaries)
    edges = cv2.Canny(gray, 50, 150)
    edge_ratio = np.sum(edges > 0) / edges.size
    
    if 0.02 < edge_ratio < 0.25:
        medical_score += 15
        reasons.append("Edge density consistent with anatomical structures")
    
    # 5. Check aspect ratio (medical images are usually square-ish)
    h, w = gray.shape
    aspect_ratio = max(h, w) / min(h, w)
    if aspect_ratio < 1.5:
        medical_score += 10
        reasons.append("Aspect ratio typical of medical scans")
    
    # 6. Check for very colorful images (likely NOT medical)
    if is_color and color_variance > 40:
        medical_score -= 30
        reasons.append("⚠️ High color variance - unusual for medical imaging")
    
    # 7. Check for text/faces (common in non-medical photos)
    # Using edge pattern analysis
    if edge_ratio > 0.30:
        medical_score -= 20
        reasons.append("⚠️ Complex edge pattern - may not be medical scan")
    
    # 8. Size check - medical images are usually decent resolution
    if h >= 200 and w >= 200:
        medical_score += 10
        reasons.append("Resolution adequate for medical imaging")
    else:
        medical_score -= 10
        reasons.append("⚠️ Low resolution for medical imaging")
    
    # 9. Check for natural scene indicators (green colors, varied hues)
    if is_color:
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        # Check for green (vegetation) or blue (sky) - unlikely in medical
        green_mask = (hsv[:,:,0] > 35) & (hsv[:,:,0] < 85) & (hsv[:,:,1] > 50)
        green_ratio = np.sum(green_mask) / green_mask.size
        if green_ratio > 0.1:
            medical_score -= 25
            reasons.append("⚠️ Natural colors detected - likely not a medical scan")
    
    # Normalize score
    medical_score = max(0, min(100, medical_score))
    
    # Determine result
    if medical_score >= 50:
        return True, medical_score, "✅ Image appears to be a valid medical scan", reasons
    elif medical_score >= 30:
        return True, medical_score, "⚠️ Image may be a medical scan, but quality is uncertain", reasons
    else:
        return False, medical_score, "❌ This does not appear to be a medical scan image", reasons


def generate_pdf_report(report_data, image):
    """Generate a downloadable PDF-style report as HTML."""
    
    # Convert image to base64
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    
    # Generate HTML report
    html_report = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>MedVision AI - Medical Analysis Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
            .header {{ background: linear-gradient(135deg, #2563eb, #1d4ed8); color: white; padding: 30px; border-radius: 10px; text-align: center; }}
            .header h1 {{ margin: 0; font-size: 28px; }}
            .header p {{ margin: 10px 0 0 0; opacity: 0.9; }}
            .content {{ background: white; padding: 30px; margin-top: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
            .section {{ margin: 20px 0; padding: 20px; border-left: 4px solid #2563eb; background: #f8fafc; }}
            .section h2 {{ color: #1e40af; margin: 0 0 15px 0; font-size: 18px; }}
            .result-box {{ padding: 20px; border-radius: 10px; margin: 20px 0; }}
            .normal {{ background: #dcfce7; border: 2px solid #22c55e; }}
            .warning {{ background: #fef3c7; border: 2px solid #f59e0b; }}
            .critical {{ background: #fee2e2; border: 2px solid #ef4444; }}
            table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
            th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #e2e8f0; }}
            th {{ background: #f1f5f9; color: #1e3a8a; }}
            .image-container {{ text-align: center; margin: 20px 0; }}
            .image-container img {{ max-width: 300px; border-radius: 10px; box-shadow: 0 4px 15px rgba(0,0,0,0.2); }}
            .footer {{ text-align: center; margin-top: 30px; padding: 20px; color: #64748b; font-size: 12px; }}
            .disclaimer {{ background: #fef3c7; padding: 15px; border-radius: 8px; margin-top: 20px; border-left: 4px solid #f59e0b; }}
            @media print {{ body {{ margin: 20px; }} }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🏥 MedVision AI</h1>
            <p>Clinical Decision Support System - Medical Analysis Report</p>
        </div>
        
        <div class="content">
            <div class="section">
                <h2>📋 Report Information</h2>
                <table>
                    <tr><th>Report ID</th><td>{report_data.get('report_id', 'N/A')}</td></tr>
                    <tr><th>Generated</th><td>{report_data.get('timestamp', 'N/A')}</td></tr>
                    <tr><th>Modality</th><td>{report_data.get('modality', 'N/A')}</td></tr>
                    <tr><th>Patient Name</th><td>{report_data.get('patient_name', 'Not Provided')}</td></tr>
                    <tr><th>Patient ID</th><td>{report_data.get('patient_id', 'Not Provided')}</td></tr>
                </table>
            </div>
            
            <div class="image-container">
                <h2>🖼️ Analyzed Image</h2>
                <img src="data:image/png;base64,{img_str}" alt="Medical Image">
            </div>
            
            <div class="result-box {'normal' if report_data.get('severity') == 'Normal' else 'warning' if 'Mild' in report_data.get('severity', '') else 'critical'}">
                <h2>🔬 Analysis Results</h2>
                <table>
                    <tr><th>Finding</th><td><strong>{report_data.get('severity', 'N/A')}</strong></td></tr>
                    <tr><th>Diagnosis</th><td>{report_data.get('diagnosis', 'N/A')}</td></tr>
                    <tr><th>AI Confidence</th><td>{report_data.get('confidence', 0)*100:.1f}%</td></tr>
                    <tr><th>Image Quality</th><td>{report_data.get('quality_score', 0)*100:.0f}%</td></tr>
                </table>
            </div>
            
            <div class="disclaimer">
                <strong>⚠️ Clinical Disclaimer:</strong><br>
                This analysis is generated by an AI system and is intended for clinical decision support only.
                All findings must be verified by a qualified radiologist or physician.
                This report does not constitute a medical diagnosis.
            </div>
        </div>
        
        <div class="footer">
            <p>🏥 MedVision AI v2.0 | Clinical Decision Support System</p>
            <p>Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p>© 2024 Medical AI Research Team</p>
        </div>
    </body>
    </html>
    """
    
    return html_report


def init_session_state():
    """Initialize session state for statistics."""
    if 'total_scans' not in st.session_state:
        st.session_state.total_scans = 0
    if 'normal_findings' not in st.session_state:
        st.session_state.normal_findings = 0
    if 'abnormal_findings' not in st.session_state:
        st.session_state.abnormal_findings = 0
    if 'scan_history' not in st.session_state:
        st.session_state.scan_history = []


def main():
    # Initialize session state
    init_session_state()
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🏥 MedVision AI</h1>
        <p>Clinical Decision Support System v2.0 | AI-Powered Medical Image Analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    model, model_path, is_demo = load_model()
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Analysis Settings")
        
        modality = st.selectbox(
            "📋 Image Modality",
            ["Chest X-Ray", "Brain MRI", "CT Scan", "Dermoscopy", "Retinal Scan", "General"]
        )
        
        st.markdown("---")
        
        # Statistics Dashboard in Sidebar
        st.markdown("## 📊 Statistics Dashboard")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Scans", st.session_state.total_scans)
        with col2:
            st.metric("This Session", len(st.session_state.scan_history))
        
        col3, col4 = st.columns(2)
        with col3:
            st.metric("✅ Normal", st.session_state.normal_findings, 
                     delta=None, delta_color="normal")
        with col4:
            st.metric("⚠️ Abnormal", st.session_state.abnormal_findings,
                     delta=None, delta_color="normal")
        
        # Success rate
        if st.session_state.total_scans > 0:
            normal_rate = (st.session_state.normal_findings / st.session_state.total_scans) * 100
            st.progress(normal_rate / 100)
            st.caption(f"Normal Finding Rate: {normal_rate:.1f}%")
        
        st.markdown("---")
        
        if is_demo:
            st.info("🔬 **Demo Mode Active**\nUsing computer vision analysis")
        else:
            st.success(f"✅ **Model Loaded**\n{os.path.basename(model_path)}")
        
        st.markdown("---")
        st.markdown("### ℹ️ System Info")
        st.markdown(f"**Version:** 2.0 Professional")
        st.markdown(f"**Date:** {datetime.now().strftime('%Y-%m-%d')}")
        st.markdown(f"**Mode:** {'Demo' if is_demo else 'Production'}")
    
    # Main content
    st.markdown("""
    <div class="status-card">
        <h3>✅ System Ready</h3>
        <p>Upload a medical image for AI-powered analysis and diagnosis support.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # File uploader
    st.markdown("## 📤 Upload Medical Image")
    
    uploaded_file = st.file_uploader(
        "Select a medical image for analysis",
        type=["png", "jpg", "jpeg", "bmp", "tiff"],
        help="Supported formats: PNG, JPG, JPEG, BMP, TIFF"
    )
    
    if uploaded_file is not None:
        # Load image
        image = Image.open(uploaded_file).convert("RGB")
        image_hash = hashlib.md5(uploaded_file.getvalue()).hexdigest()
        
        # ========== MEDICAL IMAGE VALIDATION ==========
        is_medical, med_score, med_message, med_reasons = detect_medical_image(image)
        
        if not is_medical:
            # Show warning for non-medical images
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #fee2e2, #fecaca); border: 3px solid #ef4444; 
                        border-radius: 16px; padding: 2rem; margin: 1.5rem 0;">
                <h2 style="color: #991b1b; margin: 0 0 1rem 0;">
                    🚫 Invalid Medical Image Detected
                </h2>
                <p style="color: #7f1d1d; font-size: 1.2rem; margin: 0 0 1rem 0;">
                    <strong>{med_message}</strong>
                </p>
                <p style="color: #991b1b; font-size: 1rem;">
                    Medical Scan Confidence: <strong>{med_score}%</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Show reasons
            st.markdown("### 🔍 Detection Details:")
            for reason in med_reasons:
                if "⚠️" in reason:
                    st.error(reason)
                else:
                    st.info(reason)
            
            st.markdown("""
            <div style="background: #dbeafe; border: 2px solid #3b82f6; border-radius: 12px; padding: 1.5rem; margin-top: 1rem;">
                <h3 style="color: #1e40af; margin: 0 0 0.5rem 0;">💡 Tips for Valid Medical Images:</h3>
                <ul style="color: #1e3a8a; margin: 0;">
                    <li>Upload actual X-Ray, MRI, CT Scan, or other medical imaging</li>
                    <li>Medical images are typically grayscale</li>
                    <li>Ensure the image shows anatomical structures</li>
                    <li>Avoid uploading photos, screenshots, or non-medical images</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            # Show the uploaded image anyway
            st.markdown("### 📷 Uploaded Image (Not Analyzed):")
            st.image(image, width=300)
            
            st.stop()  # Don't continue with analysis
        
        # If medical image confidence is uncertain, show warning but continue
        if med_score < 50 and is_medical:
            st.warning(f"⚠️ {med_message} (Confidence: {med_score}%)")
        
        # ========== CONTINUE WITH ANALYSIS ==========
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🖼️ Original Image")
            st.image(image, use_container_width=True)
        
        with col2:
            st.markdown("### 🔧 Enhanced Image")
            enhanced = preprocess_image(image)
            st.image(enhanced, use_container_width=True, clamp=True)
        
        # Quality score
        quality_score = calculate_quality_score(image)
        
        st.markdown(f"""
        <div class="quality-meter">
            <p style="color: #1e293b; margin: 0 0 0.8rem 0; font-size: 1.1rem;">
                <strong>📊 Image Quality Score:</strong> <span style="color: #2563eb; font-size: 1.3rem;">{quality_score*100:.0f}%</span>
            </p>
            <div style="background: #e2e8f0; border-radius: 10px; overflow: hidden; height: 16px;">
                <div style="width: {quality_score*100}%; height: 16px; background: linear-gradient(90deg, #3b82f6, #22c55e); border-radius: 10px;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Analyze
        with st.spinner("🔬 Analyzing image with AI..."):
            if model is not None and not is_demo:
                # Use trained model
                img_resized = cv2.resize(enhanced, (224, 224))
                img_normalized = img_resized.astype(np.float32) / 255.0
                img_input = np.expand_dims(img_normalized, axis=(0, -1))
                img_input = np.repeat(img_input, 3, axis=-1)
                
                predictions = model.predict(img_input, verbose=0)
                abnormality_score = float(predictions[0][0]) if predictions.shape[1] == 1 else float(np.max(predictions[0]))
            else:
                # Computer vision analysis
                features = analyze_image_features(image)
                abnormality_score = calculate_abnormality_score(features, modality)
        
        # Get diagnosis
        diagnosis, severity, icon = get_diagnosis(abnormality_score, modality)
        
        # Determine card style
        if abnormality_score < 0.35:
            card_class = "result-card"
        elif abnormality_score < 0.65:
            card_class = "result-card warning"
        else:
            card_class = "result-card critical"
        
        # Display results
        st.markdown("---")
        st.markdown(f"""
        <div class="{card_class}">
            <h2>{icon} {severity}</h2>
            <p style="font-size: 1.2rem; margin: 0.8rem 0 0 0; font-weight: 500;">
                {diagnosis}
            </p>
            <p style="margin-top: 0.8rem; font-size: 1.1rem;">
                <strong>🎯 AI Confidence:</strong> {abnormality_score*100:.1f}%
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Clinical report
        st.markdown("""
<div class="report-card">
<h2>📋 Clinical Analysis Report</h2>
</div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
**🆔 Report ID:** `{image_hash[:12].upper()}`  
**📅 Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**🏥 Modality:** {modality}

---

### 🔬 Analysis Results

| Parameter | Value |
|-----------|-------|
| **Primary Finding** | {severity} |
| **Detailed Assessment** | {diagnosis} |
| **AI Confidence** | {abnormality_score*100:.1f}% |
| **Image Quality** | {quality_score*100:.0f}% |

---

### 📊 Confidence Breakdown
        """)
        
        # Confidence bar
        st.progress(abnormality_score)
        
        # ===== DISEASE INFORMATION SECTION =====
        # Only show if there's a problem (not Normal)
        disease_info = get_disease_info(severity, modality)
        
        if disease_info:
            st.markdown("---")
            
            # Disease Info Header
            if severity == "Significant Findings":
                info_color = "#dc2626"  # Red
                bg_color = "#fef2f2"
                border_color = "#ef4444"
            elif severity == "Moderate Findings":
                info_color = "#d97706"  # Orange
                bg_color = "#fffbeb"
                border_color = "#f59e0b"
            else:
                info_color = "#2563eb"  # Blue
                bg_color = "#eff6ff"
                border_color = "#3b82f6"
            
            st.markdown(f"""
            <div style="background: {bg_color}; border: 3px solid {border_color}; border-radius: 16px; padding: 2rem; margin: 1.5rem 0;">
                <h2 style="color: {info_color}; margin: 0 0 1rem 0; font-size: 1.8rem;">
                    🏥 {disease_info['condition']}
                </h2>
                <p style="color: #374151; font-size: 1.15rem; line-height: 1.6; margin: 0;">
                    {disease_info['description']}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Create columns for detailed info
            col1, col2 = st.columns(2)
            
            with col1:
                # Possible Causes
                st.markdown("""
                <div style="background: #ffffff; border: 2px solid #e2e8f0; border-radius: 12px; padding: 1.5rem; margin: 0.5rem 0;">
                    <h3 style="color: #7c3aed; margin: 0 0 1rem 0;">🔍 Possible Causes</h3>
                </div>
                """, unsafe_allow_html=True)
                
                for cause in disease_info['possible_causes']:
                    st.markdown(f"• {cause}")
                
                # Symptoms to Watch
                st.markdown("""
                <div style="background: #ffffff; border: 2px solid #e2e8f0; border-radius: 12px; padding: 1.5rem; margin: 1rem 0 0.5rem 0;">
                    <h3 style="color: #dc2626; margin: 0 0 1rem 0;">👁️ Symptoms to Watch</h3>
                </div>
                """, unsafe_allow_html=True)
                
                for symptom in disease_info['symptoms_to_watch']:
                    st.markdown(f"⚠️ {symptom}")
            
            with col2:
                # Recommendations
                st.markdown("""
                <div style="background: #ffffff; border: 2px solid #e2e8f0; border-radius: 12px; padding: 1.5rem; margin: 0.5rem 0;">
                    <h3 style="color: #059669; margin: 0 0 1rem 0;">✅ Recommended Actions</h3>
                </div>
                """, unsafe_allow_html=True)
                
                for i, rec in enumerate(disease_info['recommendations'], 1):
                    if "URGENT" in rec:
                        st.markdown(f"**{rec}**")
                    else:
                        st.markdown(f"{i}. {rec}")
                
                # Next Steps Box
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #dbeafe, #ede9fe); border: 2px solid #6366f1; border-radius: 12px; padding: 1.5rem; margin-top: 1rem;">
                    <h4 style="color: #4338ca; margin: 0 0 0.5rem 0;">📞 Next Steps</h4>
                    <p style="color: #3730a3; margin: 0; font-size: 1rem;">
                        Please consult with your healthcare provider to discuss these findings and determine the appropriate course of action.
                    </p>
                </div>
                """, unsafe_allow_html=True)
        
        else:
            # Normal result - show positive message
            st.markdown("""
            <div style="background: linear-gradient(135deg, #dcfce7, #d1fae5); border: 3px solid #22c55e; border-radius: 16px; padding: 2rem; margin: 1.5rem 0; text-align: center;">
                <h2 style="color: #166534; margin: 0 0 1rem 0; font-size: 2rem;">
                    ✅ No Significant Abnormalities Detected
                </h2>
                <p style="color: #15803d; font-size: 1.2rem; margin: 0;">
                    The AI analysis did not detect any significant abnormalities in this image.
                    Continue with regular health check-ups as recommended by your healthcare provider.
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Detailed analysis
        with st.expander("📊 Detailed Feature Analysis"):
            if is_demo or model is None:
                features = analyze_image_features(image)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Edge Density", f"{features['edge_density']*100:.1f}%")
                    st.metric("Asymmetry", f"{features['asymmetry']:.1f}")
                
                with col2:
                    st.metric("Texture Variance", f"{features['texture_variance']:.0f}")
                    st.metric("Histogram Entropy", f"{features['histogram_entropy']:.2f}")
                
                with col3:
                    st.metric("Dark Regions", f"{features['dark_region_ratio']*100:.1f}%")
                    st.metric("Bright Regions", f"{features['bright_region_ratio']*100:.1f}%")
        
        # Disclaimer
        st.markdown("""
<div class="disclaimer-box">
<h3>⚠️ Clinical Disclaimer</h3>
<p>This analysis is generated by an AI system and is intended for <strong>clinical decision support only</strong>.</p>
<p>All findings must be verified by a qualified radiologist or physician.</p>
<p>This report does not constitute a medical diagnosis.</p>
</div>
        """, unsafe_allow_html=True)
        
        # ========== UPDATE STATISTICS ==========
        # Use image hash to track unique scans
        if image_hash not in [h.get('hash') for h in st.session_state.scan_history]:
            st.session_state.total_scans += 1
            if severity == "Normal":
                st.session_state.normal_findings += 1
            else:
                st.session_state.abnormal_findings += 1
            
            st.session_state.scan_history.append({
                'hash': image_hash,
                'timestamp': datetime.now().isoformat(),
                'severity': severity,
                'modality': modality
            })
        
        # ========== PDF DOWNLOAD SECTION ==========
        st.markdown("---")
        st.markdown("## 📥 Download Report")
        
        # Prepare report data
        report_data = {
            "report_id": image_hash[:12].upper(),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "modality": modality,
            "severity": severity,
            "diagnosis": diagnosis,
            "confidence": abnormality_score,
            "quality_score": quality_score,
            "patient_name": "",
            "patient_id": "",
            "mode": "Demo" if is_demo else "Production"
        }
        
        # Generate HTML report
        html_report = generate_pdf_report(report_data, image)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Download HTML Report (opens as printable PDF)
            st.download_button(
                label="📄 Download Report (HTML/Print to PDF)",
                data=html_report,
                file_name=f"MedVision_Report_{image_hash[:8]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                mime="text/html",
                help="Download report as HTML - Open in browser and Print to PDF",
                use_container_width=True
            )
        
        with col2:
            # Download JSON data
            import json
            json_data = json.dumps(report_data, indent=2)
            st.download_button(
                label="📊 Download Data (JSON)",
                data=json_data,
                file_name=f"MedVision_Data_{image_hash[:8]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                help="Download raw analysis data as JSON",
                use_container_width=True
            )
        
        st.info("💡 **Tip:** Download the HTML report and open it in your browser, then use Print → Save as PDF for a professional PDF report.")
        
        # Export data expander
        with st.expander("📋 View Report Data"):
            st.json(report_data)
    
    # Footer
    st.markdown("""
    <div class="footer">
        <p>🏥 MedVision AI v2.0 | Clinical Decision Support System</p>
        <p>⚠️ For clinical decision support only. Not a substitute for professional medical diagnosis.</p>
        <p>© 2024 Medical AI Research Team</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
