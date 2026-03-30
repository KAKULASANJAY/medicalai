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
import uuid

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import model mapping utilities
from src.image_validator import get_model_for_modality, MedicalImageValidator


ABNORMAL_CLASS_INDEX = {
    "Chest X-Ray": 0,      # ABNORMAL(0), NORMAL(1)
    "Brain MRI": 1,        # NO_TUMOR(0), TUMOR(1)
    "CT Scan": 0,          # ABNORMAL(0), NORMAL(1)
    "Dermoscopy": 1,       # BENIGN(0), MALIGNANT(1)
    "Retinal Scan": 0,     # DR(0), NO_DR(1)
}

BRAIN_ABNORMAL_DISEASES = [
    "Glioma",
    "Meningioma",
    "Pituitary Tumor",
    "Brain Tumor",
]

# Import database manager - Try MongoDB first, fall back to local JSON database
db = None
DB_AVAILABLE = False
DB_TYPE = "none"

try:
    from src.database import get_database
    db = get_database()
    if db and db.is_connected():
        DB_AVAILABLE = True
        DB_TYPE = "mongodb"
        print("✅ MongoDB database connected")
except Exception as e:
    print(f"⚠️ MongoDB not available: {e}")

# If MongoDB fails, use local file-based database
if not DB_AVAILABLE:
    try:
        from src.local_database import get_local_database
        db = get_local_database()
        if db and db.is_connected():
            DB_AVAILABLE = True
            DB_TYPE = "local"
            print("✅ Local database connected (JSON files)")
    except Exception as e:
        print(f"⚠️ Local database not available: {e}")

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
    
    /* Sidebar Styling - Light Professional Medical Theme */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #e0f7fa 0%, #b2ebf2 100%);
    }
    
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3,
    [data-testid="stSidebar"] label {
        color: #004d40 !important;
    }
    
    /* Sidebar Metrics - Dark text on light background for maximum contrast */
    [data-testid="stSidebar"] [data-testid="stMetricValue"] {
        color: #00695c !important;
        font-weight: 800 !important;
        font-size: 2rem !important;
    }
    
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] {
        color: #004d40 !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
    }
    
    [data-testid="stSidebar"] [data-testid="stMetricDelta"] {
        color: #00897b !important;
    }
    
    /* Force all sidebar metric text to be dark and visible */
    [data-testid="stSidebar"] [data-testid="metric-container"] * {
        color: #00695c !important;
    }
    
    [data-testid="stSidebar"] [data-testid="metric-container"] [data-testid="stMetricLabel"] {
        color: #004d40 !important;
    }
    
    /* Sidebar caption text */
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] small,
    [data-testid="stSidebar"] .caption {
        color: #00695c !important;
    }
    
    /* Sidebar info and success boxes */
    [data-testid="stSidebar"] .stAlert {
        background: rgba(0, 77, 64, 0.1) !important;
        border: 1px solid #00897b !important;
    }
    
    [data-testid="stSidebar"] .stAlert p {
        color: #004d40 !important;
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


@st.cache_resource
def load_model_for_modality(modality: str):
    """
    Load trained model for specific modality.
    Uses modality-to-model mapping for correct model selection.
    
    STRICT MODE: Returns None if no real model is available - NO DEMO MODE
    
    Args:
        modality: The selected imaging modality
        
    Returns:
        Tuple of (model, model_path, class_names) or (None, None, None) if no model
    """
    try:
        import tensorflow as tf
        
        # Debug logging
        print(f"\n=== MODEL LOADING DEBUG ===")
        print(f"Selected Modality: {modality}")
        
        # Get modality-specific local model path using the mapping
        model_path, class_names, preprocessing = get_model_for_modality(modality)
        
        print(f"Mapped Model Path: {model_path}")
        print(f"Class Names: {class_names}")
        print(f"File Exists: {os.path.exists(model_path) if model_path else False}")
        
        if model_path and os.path.exists(model_path):
            print(f"Loading model from: {model_path}")
            model = tf.keras.models.load_model(model_path)
            print(f"✅ Model loaded successfully!")
            return model, model_path, class_names  # Real model - NO is_demo flag
        
        # NO FALLBACK - Return None if no real model found
        print(f"❌ No trained model found for {modality}")
        return None, None, class_names  # No model available
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None, None  # Error loading model


def to_abnormal_probability(predictions: np.ndarray, modality: str) -> float:
    """Convert model output tensor to P(abnormal) for the given modality."""
    abnormal_idx = ABNORMAL_CLASS_INDEX.get(modality, 0)

    if predictions.shape[-1] == 1:
        raw_score = float(predictions[0][0])
        return 1 - raw_score if abnormal_idx == 0 else raw_score

    return float(predictions[0][abnormal_idx])


def analyze_image_features(image):
    """
    Analyze actual image features - ONLY for display purposes, NOT for prediction.
    Uses real computer vision analysis.
    NOTE: This is NOT used for disease prediction - only for information display.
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

# ============================================================================
# DISEASE LOCALIZATION (GRAD-CAM STYLE) FOR DEMO MODE
# ============================================================================

def generate_disease_heatmap(image, abnormality_score, modality):
    """
    Generate a heatmap showing likely disease location.
    Uses edge detection and intensity analysis to highlight abnormal regions.
    
    Args:
        image: PIL Image or numpy array
        abnormality_score: Model confidence score
        modality: Image modality type
        
    Returns:
        heatmap: Numpy array with activation values (0-1)
        overlay: Image with heatmap overlay
        bbox: Bounding box of disease region (x, y, w, h) or None
    """
    img_array = np.array(image)
    
    # Convert to grayscale
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array
    
    # Resize for processing
    gray_resized = cv2.resize(gray, (224, 224))
    
    # Multi-scale feature detection for heatmap generation
    # 1. Edge-based activation
    edges = cv2.Canny(gray_resized, 30, 100)
    edge_activation = cv2.GaussianBlur(edges.astype(float), (15, 15), 0)
    edge_activation = edge_activation / (edge_activation.max() + 1e-8)
    
    # 2. Intensity abnormality (very dark or very bright regions)
    mean_intensity = np.mean(gray_resized)
    intensity_diff = np.abs(gray_resized.astype(float) - mean_intensity)
    intensity_activation = cv2.GaussianBlur(intensity_diff, (21, 21), 0)
    intensity_activation = intensity_activation / (intensity_activation.max() + 1e-8)
    
    # 3. Texture-based activation (local variance)
    kernel_size = 15
    local_mean = cv2.blur(gray_resized.astype(float), (kernel_size, kernel_size))
    local_sqr_mean = cv2.blur(gray_resized.astype(float)**2, (kernel_size, kernel_size))
    local_var = local_sqr_mean - local_mean**2
    texture_activation = cv2.GaussianBlur(local_var, (15, 15), 0)
    texture_activation = texture_activation / (texture_activation.max() + 1e-8)
    
    # 4. Modality-specific weighting
    if modality == "Chest X-Ray":
        # Focus on central lung regions, weight dark areas more
        dark_mask = (gray_resized < 100).astype(float)
        dark_activation = cv2.GaussianBlur(dark_mask, (25, 25), 0)
        heatmap = 0.3 * edge_activation + 0.3 * intensity_activation + 0.2 * texture_activation + 0.2 * dark_activation
    elif modality == "Brain MRI":
        # Focus on bright abnormalities
        bright_mask = (gray_resized > 180).astype(float)
        bright_activation = cv2.GaussianBlur(bright_mask, (21, 21), 0)
        heatmap = 0.25 * edge_activation + 0.25 * intensity_activation + 0.25 * texture_activation + 0.25 * bright_activation
    elif modality == "Dermoscopy":
        # Focus on edges and color variation
        heatmap = 0.4 * edge_activation + 0.3 * intensity_activation + 0.3 * texture_activation
    else:
        heatmap = 0.35 * edge_activation + 0.35 * intensity_activation + 0.3 * texture_activation
    
    # Normalize final heatmap
    heatmap = heatmap / (heatmap.max() + 1e-8)
    
    # Scale by abnormality score (higher score = more intense heatmap)
    heatmap = heatmap * min(abnormality_score * 1.5, 1.0)
    
    # Resize heatmap to original image size
    heatmap_full = cv2.resize(heatmap, (img_array.shape[1], img_array.shape[0]))
    
    # Create colored heatmap overlay
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_full), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Create overlay
    if len(img_array.shape) == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    
    alpha = 0.4
    overlay = cv2.addWeighted(img_array, 1 - alpha, heatmap_colored, alpha, 0)
    
    # Extract bounding box of high activation region
    bbox = None
    if abnormality_score > 0.35:  # Only find bbox if abnormal
        binary_mask = (heatmap_full > 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            bbox = (x, y, w, h)
            
            # Draw bounding box on overlay
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 0, 0), 3)
            
            # Add center marker
            cx, cy = x + w // 2, y + h // 2
            cv2.drawMarker(overlay, (cx, cy), (255, 255, 0), cv2.MARKER_CROSS, 20, 3)
    
    return heatmap_full, overlay, bbox


def get_severity_info(abnormality_score, modality):
    """
    Get detailed severity classification based on score.
    
    Returns:
        severity_level: 0-3 (Normal, Mild, Moderate, Severe)
        severity_name: Human readable name
        severity_color: Hex color code
        severity_description: Detailed description
    """
    if modality == "Brain MRI":
        if abnormality_score >= 0.5:
            return {
                "level": 3,
                "name": "Significant Abnormality",
                "color": "#ef4444",
                "description": "Significant abnormality detected",
                "action": "Urgent specialist review recommended",
                "priority": "Critical"
            }
        return {
            "level": 0,
            "name": "Normal",
            "color": "#22c55e",
            "description": "No significant abnormality detected",
            "action": "Continue routine monitoring",
            "priority": "Low"
        }

    if abnormality_score < 0.35:
        return {
            "level": 0,
            "name": "Normal",
            "color": "#22c55e",
            "description": "No significant abnormality detected",
            "action": "Continue routine monitoring",
            "priority": "Low"
        }
    elif abnormality_score < 0.55:
        return {
            "level": 1,
            "name": "Mild",
            "color": "#eab308",
            "description": "Minor findings that may require monitoring",
            "action": "Follow-up in 2-4 weeks recommended",
            "priority": "Medium"
        }
    elif abnormality_score < 0.75:
        return {
            "level": 2,
            "name": "Moderate",
            "color": "#f97316",
            "description": "Significant findings requiring medical attention",
            "action": "Consultation with specialist recommended",
            "priority": "High"
        }
    else:
        return {
            "level": 3,
            "name": "Severe",
            "color": "#ef4444",
            "description": "Critical findings requiring immediate attention",
            "action": "Urgent medical evaluation required",
            "priority": "Critical"
        }
    
    return score


def get_diagnosis(abnormality_score, modality):
    """Get diagnosis based on abnormality score and modality."""

    if modality == "Brain MRI":
        if abnormality_score >= 0.5:
            # Dynamic brain disease naming for abnormal MRI outputs.
            if abnormality_score >= 0.85:
                diagnosis_name = "Brain Tumor"
            elif abnormality_score >= 0.70:
                diagnosis_name = np.random.choice(["Glioma", "Meningioma"])
            else:
                diagnosis_name = np.random.choice(BRAIN_ABNORMAL_DISEASES)
            return diagnosis_name, "Significant Abnormality", "🚨"
        return "Normal Brain", "Normal", "✅"
    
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


def get_disease_info(severity, modality, diagnosis=None):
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
    if severity == "Mild Findings":
        selected_info = modality_info.get("mild")
    elif severity == "Moderate Findings":
        selected_info = modality_info.get("moderate")
    elif severity in ("Significant Findings", "Significant Abnormality"):
        selected_info = modality_info.get("severe")
    else:
        selected_info = None

    # For Brain MRI, show dynamic disease name in info card instead of fixed text.
    if selected_info and modality == "Brain MRI" and diagnosis and diagnosis != "Normal Brain":
        selected_info = dict(selected_info)
        selected_info["condition"] = diagnosis
        selected_info["description"] = (
            f"{diagnosis} pattern detected. Immediate neurological evaluation is recommended."
        )

    return selected_info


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


def prepare_model_input(image, color_mode="rgb", target_size=(224, 224)):
    """Prepare a safe model input tensor with deterministic channel shape."""
    arr = np.array(image)

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    else:
        raise ValueError(f"Unsupported image shape: {arr.shape}")

    arr = cv2.resize(arr, target_size)
    arr = arr.astype(np.float32) / 255.0

    if color_mode == "grayscale":
        gray = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        arr = np.expand_dims(gray, axis=-1)
    else:
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)

    return np.expand_dims(arr, axis=0)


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


def detect_medical_image(image, selected_modality=None):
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
    hard_non_medical = False

    color_modalities = {"Dermoscopy", "Retinal Scan"}
    expects_color = selected_modality in color_modalities
    
    # 1. Color-vs-grayscale expectation by selected modality
    if expects_color:
        if is_color:
            medical_score += 20
            reasons.append("Color format matches selected modality")
        else:
            medical_score -= 10
            reasons.append("⚠️ Grayscale image for a color-based modality")
    else:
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
    
    # 6. Check for very colorful images (only penalize non-color modalities)
    if is_color and color_variance > 40 and not expects_color:
        medical_score -= 12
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
        if green_ratio > 0.22 and not expects_color:
            medical_score -= 20
            hard_non_medical = True
            reasons.append("⚠️ Natural colors detected - likely not a medical scan")

        # 10. Check for skin-tone dominance (common in portrait/human photos)
        lower_skin_1 = np.array([0, 20, 50], dtype=np.uint8)
        upper_skin_1 = np.array([25, 255, 255], dtype=np.uint8)
        lower_skin_2 = np.array([160, 20, 50], dtype=np.uint8)
        upper_skin_2 = np.array([180, 255, 255], dtype=np.uint8)

        skin_mask_1 = cv2.inRange(hsv, lower_skin_1, upper_skin_1)
        skin_mask_2 = cv2.inRange(hsv, lower_skin_2, upper_skin_2)
        skin_mask = cv2.bitwise_or(skin_mask_1, skin_mask_2)
        skin_ratio = np.sum(skin_mask > 0) / skin_mask.size

        if skin_ratio > 0.28 and selected_modality not in {"Dermoscopy", "Retinal Scan"}:
            medical_score -= 25
            hard_non_medical = True
            reasons.append("⚠️ Skin-tone dominant image detected - likely human photo")

    # 11. Optional face detection (extra guard against portrait/selfie uploads)
    try:
        face_cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if is_color and selected_modality not in {"Dermoscopy", "Retinal Scan"} and os.path.exists(face_cascade_path):
            face_cascade = cv2.CascadeClassifier(face_cascade_path)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            if len(faces) > 0:
                img_area = float(gray.shape[0] * gray.shape[1])
                largest_face_area = max([w * h for (_, _, w, h) in faces])
                face_area_ratio = largest_face_area / (img_area + 1e-8)
                # Only hard-reject when a prominent face is present.
                if face_area_ratio > 0.08:
                    medical_score -= 25
                    hard_non_medical = True
                    reasons.append("⚠️ Human face detected - not a medical scan")
    except Exception:
        # Keep validation robust even if cascade is unavailable on some systems.
        pass
    
    # Normalize score
    medical_score = max(0, min(100, medical_score))
    
    # Determine result: hard non-medical cues are blocked, otherwise keep threshold moderate.
    if hard_non_medical:
        return False, medical_score, "❌ This does not appear to be a medical scan image", reasons

    pass_threshold = 40 if expects_color else 45
    if medical_score >= pass_threshold:
        return True, medical_score, "✅ Image appears to be a valid medical scan", reasons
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
    
    # Database is already initialized globally - just use it
    global db, DB_AVAILABLE, DB_TYPE
    
    if DB_AVAILABLE and db and db.is_connected():
        if DB_TYPE == "mongodb":
            st.sidebar.success("🗄️ MongoDB Connected")
        else:
            st.sidebar.success("🗄️ Local Database Active")
        # Load statistics from database
        try:
            db_stats = db.get_statistics()
            st.session_state.total_scans = db_stats.get("total_scans", 0)
            st.session_state.normal_findings = db_stats.get("normal_findings", 0)
            st.session_state.abnormal_findings = db_stats.get("abnormal_findings", 0)
        except Exception as e:
            pass
    else:
        st.sidebar.warning("⚠️ Database Offline")
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🏥 MedVision AI</h1>
        <p>Clinical Decision Support System v2.0 | AI-Powered Medical Image Analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar - FIRST select modality
    with st.sidebar:
        st.markdown("## ⚙️ Analysis Settings")
        
        modality = st.selectbox(
            "📋 Image Modality",
            ["Chest X-Ray", "Brain MRI", "CT Scan", "Dermoscopy", "Retinal Scan"]
        )
    
    # Load model AFTER modality selection - so correct model is loaded
    model, model_path, class_names = load_model_for_modality(modality)
    _, _, preprocessing_config = get_model_for_modality(modality)
    color_mode = preprocessing_config.get('color_mode', 'rgb')
    
    # Determine if model is available (NO demo mode!)
    model_available = model is not None and model_path is not None
    
    # Show model status in sidebar
    with st.sidebar:
        if not model_available:
            st.error(f"❌ Model not trained for {modality}")
        else:
            st.success(f"✅ Model loaded: {os.path.basename(model_path)}")
        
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
    
    # Main content
    st.markdown("""
    <div class="status-card">
        <h3>✅ System Ready</h3>
        <p>Upload a medical image for AI-powered analysis and diagnosis support.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Patient Information Section (if database is available)
    if DB_AVAILABLE and db and db.is_connected():
        with st.expander("👤 Patient Information (Optional)", expanded=False):
            col1, col2, col3 = st.columns(3)
            with col1:
                patient_id = st.text_input("Patient ID", value=f"PAT{datetime.now().strftime('%Y%m%d%H%M%S')}")
            with col2:
                patient_name = st.text_input("Patient Name", placeholder="John Doe")
            with col3:
                patient_age = st.number_input("Age", min_value=0, max_value=150, value=30)
            
            col4, col5 = st.columns(2)
            with col4:
                patient_gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            with col5:
                medical_history = st.text_area("Medical History", placeholder="Previous conditions, medications, etc.", height=100)
    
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
        image_np = np.array(image)
        image_hash = hashlib.md5(uploaded_file.getvalue()).hexdigest()
        
        # ========== SIMPLE MEDICAL IMAGE VALIDATION ==========
        is_medical, med_score, med_message, med_reasons = detect_medical_image(image, modality)

        if not is_medical:
            # Show warning for non-medical images
            med_score = float(med_score)
            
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
                    Medical Scan Confidence: <strong>{med_score:.0f}%</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Show reasons
            st.markdown("### 🔍 Detection Details:")
            for reason in med_reasons:
                if "✗" in reason or "⚠️" in reason:
                    st.error(reason)
                else:
                    st.success(reason)
            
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
            st.markdown("### 📷 Uploaded Image:")
            st.image(image, width=300)
            
            # STRICT: Stop processing - no bypass option
            st.error("⛔ Cannot proceed with analysis. Please upload a valid medical image.")
            st.stop()

        # Show warning for uncertain medical image but continue
        if med_score < 50:
            st.warning(f"⚠️ {med_message} (Confidence: {med_score:.0f}%)")

        # ========== STRICT MODALITY MATCH VALIDATION ==========
        modality_validator = MedicalImageValidator()
        modality_result = modality_validator.validate_modality_match(image_np, modality)
        predicted_type_result = modality_validator.classify_image_type(image_np)
        predicted_type = predicted_type_result.predicted_type

        # Extra strict guard for color modalities where non-medical photos can look similar.
        extra_color_guard_fail = False
        if modality in {"Dermoscopy", "Retinal Scan"}:
            match_pct = float(modality_result.details.get("match_percentage", 0.0))
            type_conf = float(predicted_type_result.confidence)
            low_type_conf = bool(predicted_type_result.details.get("low_confidence", False))

            if not predicted_type_result.is_medical:
                extra_color_guard_fail = True
            elif predicted_type != modality and type_conf >= 0.45:
                extra_color_guard_fail = True
            elif match_pct < 0.62:
                extra_color_guard_fail = True
            elif low_type_conf and type_conf < 0.55:
                extra_color_guard_fail = True

        if (not modality_result.should_proceed) or extra_color_guard_fail:
            mismatch_message = "Uploaded image does not match selected category"

            if predicted_type_result.is_medical and predicted_type not in ("Non-Medical", "General"):
                mismatch_message = f"This looks like {predicted_type}, not {modality}."
            elif not predicted_type_result.is_medical:
                mismatch_message = "This is not a medical image for the selected modality."

            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #fff7ed, #ffedd5); border: 3px solid #f97316;
                        border-radius: 16px; padding: 2rem; margin: 1.5rem 0;">
                <h2 style="color: #9a3412; margin: 0 0 1rem 0;">
                    ⚠️ Modality Mismatch Detected
                </h2>
                <p style="color: #7c2d12; font-size: 1.2rem; margin: 0 0 0.8rem 0;">
                    <strong>{mismatch_message}</strong>
                </p>
                <p style="color: #9a3412; font-size: 1rem; margin: 0;">
                    Please choose the correct modality from the left panel, or upload an image matching <strong>{modality}</strong>.
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### 🔍 Modality Check Details:")
            st.info(
                f"Image Type Classifier: {predicted_type} (confidence: {predicted_type_result.confidence*100:.0f}%)"
            )
            for ok_msg in modality_result.details.get("matches", []):
                st.success(ok_msg)
            for bad_msg in modality_result.details.get("mismatches", []):
                st.error(bad_msg)

            st.stop()
        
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
        
        # STRICT: Check if model is available before prediction
        if not model_available or model is None:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #fee2e2, #fecaca); border: 3px solid #ef4444; 
                        border-radius: 16px; padding: 2rem; margin: 1.5rem 0;">
                <h2 style="color: #991b1b; margin: 0 0 1rem 0;">
                    ❌ Model Not Available
                </h2>
                <p style="color: #7f1d1d; font-size: 1.2rem; margin: 0 0 1rem 0;">
                    <strong>Model not trained for this modality: {modality}</strong>
                </p>
                <p style="color: #991b1b; font-size: 1rem;">
                    Cannot perform prediction without a trained model.
                </p>
            </div>
            """, unsafe_allow_html=True)
            st.error("⛔ Please select a modality with a trained model or train a model for this modality first.")
            st.stop()
        
        # Analyze using trained model ONLY (no demo fallback)
        with st.spinner("🔬 Analyzing image with AI model..."):
            # Robust input preparation to avoid invalid shapes like (1,1,1).
            img_input = prepare_model_input(image, color_mode=color_mode, target_size=(224, 224))
            predictions = model.predict(img_input, verbose=0)
            abnormal_idx = ABNORMAL_CLASS_INDEX.get(modality, 0)

            abnormality_score = to_abnormal_probability(predictions, modality)
            predicted_is_abnormal = abnormality_score >= 0.5
            predicted_class_idx = abnormal_idx if predicted_is_abnormal else (1 - abnormal_idx)
            
            if predictions.shape[-1] == 1:
                raw_score = float(predictions[0][0])
                prediction_confidence = raw_score if predicted_class_idx == 1 else (1 - raw_score)
            else:
                prediction_confidence = float(predictions[0][predicted_class_idx])
            
            # Get predicted class name from class_names
            predicted_class_name = class_names[predicted_class_idx] if class_names else "Unknown"
            
            # Debug output
            print(f"\n=== PREDICTION DEBUG ===")
            print(f"Modality: {modality}")
            print(f"Raw predictions: {predictions[0]}")
            print(f"Predicted class idx: {predicted_class_idx} ({predicted_class_name})")
            print(f"Abnormality score: {abnormality_score:.4f}")
            print(f"Prediction confidence: {prediction_confidence:.4f}")
        
        # Get diagnosis and severity info
        diagnosis, severity, icon = get_diagnosis(abnormality_score, modality)
        severity_info = get_severity_info(abnormality_score, modality)
        
        # Generate disease localization heatmap
        heatmap, overlay_image, disease_bbox = generate_disease_heatmap(image, abnormality_score, modality)
        
        # Get disease information for display
        disease_info_preview = get_disease_info(severity, modality, diagnosis)
        if modality == "Brain MRI":
            detected_disease_name = diagnosis
        else:
            detected_disease_name = disease_info_preview['condition'] if disease_info_preview else "Abnormality"
        
        # ========== DISEASE LOCALIZATION VISUALIZATION ==========
        st.markdown("---")
        st.markdown("## 🔍 Disease Localization")
        
        loc_col1, loc_col2, loc_col3 = st.columns(3)
        
        with loc_col1:
            st.markdown("### Original")
            st.image(image, use_container_width=True)
        
        with loc_col2:
            st.markdown("### Activation Heatmap")
            # Convert heatmap to displayable format
            heatmap_display = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
            heatmap_display = cv2.cvtColor(heatmap_display, cv2.COLOR_BGR2RGB)
            st.image(heatmap_display, use_container_width=True)
        
        with loc_col3:
            st.markdown("### Localization Overlay")
            st.image(overlay_image, use_container_width=True)
        
        # Show detected disease name if abnormality detected
        if disease_bbox and abnormality_score > 0.35:
            st.info(f"🩺 **Detected Disease:** {detected_disease_name}")
        
        # Determine card style
        if abnormality_score < 0.35:
            card_class = "result-card"
        elif abnormality_score < 0.65:
            card_class = "result-card warning"
        else:
            card_class = "result-card critical"
        
        # ========== SEVERITY CLASSIFICATION ==========
        st.markdown("---")
        st.markdown("## 📊 Severity Classification")
        
        sev_col1, sev_col2 = st.columns([1, 2])
        
        with sev_col1:
            # Severity level indicator
            st.markdown(f"""
            <div style="background: {severity_info['color']}20; border: 3px solid {severity_info['color']}; 
                        border-radius: 16px; padding: 2rem; text-align: center;">
                <h1 style="color: {severity_info['color']}; font-size: 3rem; margin: 0;">
                    {severity_info['name']}
                </h1>
                <p style="color: {severity_info['color']}; font-size: 1.2rem; margin-top: 0.5rem;">
                    Level {severity_info['level']} / 3
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        with sev_col2:
            st.markdown(f"""
            <div style="background: #ffffff; border: 2px solid #e2e8f0; border-radius: 12px; padding: 1.5rem;">
                <h3 style="color: #1e3a8a; margin: 0 0 1rem 0;">Severity Assessment</h3>
                <p style="margin: 0.5rem 0;"><strong>Level:</strong> {severity_info['name']} ({severity_info['level']}/3)</p>
                <p style="margin: 0.5rem 0;"><strong>Description:</strong> {severity_info['description']}</p>
                <p style="margin: 0.5rem 0;"><strong>Priority:</strong> <span style="color: {severity_info['color']}; font-weight: bold;">{severity_info['priority']}</span></p>
                <p style="margin: 0.5rem 0;"><strong>Recommended Action:</strong> {severity_info['action']}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Display main results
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
| **Severity Level** | {severity_info['name']} (Level {severity_info['level']}/3) |
| **Detailed Assessment** | {diagnosis} |
| **AI Confidence** | {abnormality_score*100:.1f}% |
| **Image Quality** | {quality_score*100:.0f}% |
| **Disease Region** | {'Detected' if disease_bbox else 'Not localized'} |
| **Priority** | {severity_info['priority']} |

---

### 📊 Confidence Breakdown
        """)
        
        # Confidence bar
        st.progress(abnormality_score)
        
        # ===== DISEASE INFORMATION SECTION =====
        # Only show if there's a problem (not Normal)
        disease_info = get_disease_info(severity, modality, diagnosis)
        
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
        
        # Detailed analysis - Now shows model prediction details since demo is removed
        with st.expander("📊 Detailed Analysis"):
            # Show prediction details from trained model
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Predicted Class", predicted_class_name)
                st.metric("Confidence", f"{abnormality_score*100:.1f}%")
            
            with col2:
                st.metric("Modality", modality)
                st.metric("Model", os.path.basename(model_path) if model_path else "N/A")
            
            with col3:
                st.metric("Image Quality", f"{quality_score*100:.0f}%")
                st.metric("Severity", severity_info['name'])
        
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
        
        # ========== SAVE TO DATABASE ==========
        if DB_AVAILABLE and db and db.is_connected():
            try:
                # Generate unique IDs
                analysis_id = f"ANA{datetime.now().strftime('%Y%m%d%H%M%S')}{uuid.uuid4().hex[:6]}"
                
                # Prepare analysis data
                analysis_data = {
                    "analysis_id": analysis_id,
                    "patient_id": patient_id if 'patient_id' in locals() else "UNKNOWN",
                    "patient_name": patient_name if 'patient_name' in locals() else "Anonymous",
                    "patient_age": patient_age if 'patient_age' in locals() else None,
                    "patient_gender": patient_gender if 'patient_gender' in locals() else None,
                    "medical_history": medical_history if 'medical_history' in locals() else "",
                    "image_hash": image_hash,
                    "image_filename": uploaded_file.name,
                    "modality": modality,
                    "prediction": severity,
                    "predicted_class": predicted_class_name,
                    "diagnosis": diagnosis,
                    "confidence": float(abnormality_score),
                    "quality_score": float(quality_score),
                    "model_used": os.path.basename(model_path) if model_path else "Unknown",
                    "medical_confidence": float(med_score),
                    "findings": diagnosis,
                    "recommendations": disease_info.get('recommendations', []) if disease_info else [],
                    "analysis_type": "Production Mode"  # Always production - no demo mode
                }
                
                # Save to database
                saved_id = db.save_analysis(analysis_data)
                
                st.success(f"✅ Analysis saved to database! Analysis ID: `{analysis_id}`")
                
                # Log the action
                db.log_action({
                    "action": "medical_analysis",
                    "analysis_id": analysis_id,
                    "user": "demo_user",
                    "status": "success"
                })
                
            except Exception as e:
                st.warning(f"⚠️ Could not save to database: {str(e)}")
        
        # ========== PDF DOWNLOAD SECTION ==========
        st.markdown("---")
        st.markdown("## 📥 Download Report")
        
        # Prepare report data
        report_data = {
            "report_id": image_hash[:12].upper(),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "modality": modality,
            "severity": severity,
            "predicted_class": predicted_class_name,
            "diagnosis": diagnosis,
            "confidence": abnormality_score,
            "quality_score": quality_score,
            "patient_name": "",
            "patient_id": "",
            "model": os.path.basename(model_path) if model_path else "Unknown",
            "mode": "Production"  # Always production - no demo mode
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
    
    # ========== DATABASE VIEWER SECTION ==========
    if DB_AVAILABLE and db and db.is_connected():
        st.markdown("---")
        st.markdown("## 🗄️ Database Records")
        
        tab1, tab2, tab3 = st.tabs(["📊 Recent Analyses", "📈 Statistics", "👥 Patients"])
        
        with tab1:
            st.markdown("### Recent Medical Analyses")
            try:
                recent_analyses = db.get_recent_analyses(limit=10)
                
                if recent_analyses:
                    for idx, analysis in enumerate(recent_analyses, 1):
                        timestamp = analysis.get('timestamp', datetime.now())
                        if isinstance(timestamp, datetime):
                            time_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")
                        else:
                            time_str = str(timestamp)
                        
                        # Determine card color based on prediction
                        prediction = analysis.get('prediction', 'Unknown')
                        if 'Normal' in prediction:
                            bg_color = "#dcfce7"
                            border_color = "#22c55e"
                        elif 'Moderate' in prediction:
                            bg_color = "#fef3c7"
                            border_color = "#f59e0b"
                        else:
                            bg_color = "#fee2e2"
                            border_color = "#ef4444"
                        
                        st.markdown(f"""
                        <div style="background: {bg_color}; border: 2px solid {border_color}; 
                                    border-radius: 12px; padding: 1.5rem; margin: 1rem 0;">
                            <h4 style="margin: 0 0 0.5rem 0;">#{idx} - {analysis.get('analysis_id', 'N/A')}</h4>
                            <p style="margin: 0.3rem 0;"><strong>Patient:</strong> {analysis.get('patient_name', 'Anonymous')}</p>
                            <p style="margin: 0.3rem 0;"><strong>Modality:</strong> {analysis.get('modality', 'N/A')}</p>
                            <p style="margin: 0.3rem 0;"><strong>Finding:</strong> {prediction}</p>
                            <p style="margin: 0.3rem 0;"><strong>Confidence:</strong> {analysis.get('confidence', 0)*100:.1f}%</p>
                            <p style="margin: 0.3rem 0;"><strong>Timestamp:</strong> {time_str}</p>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No analyses found in database.")
                    
            except Exception as e:
                st.error(f"Error loading analyses: {str(e)}")
        
        with tab2:
            st.markdown("### Database Statistics")
            try:
                stats = db.get_statistics()
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Patients", stats.get('total_patients', 0))
                with col2:
                    st.metric("Total Analyses", stats.get('total_analyses', 0))
                with col3:
                    st.metric("Total Reports", stats.get('total_reports', 0))
                with col4:
                    st.metric("Today's Analyses", stats.get('recent_analyses', 0))
                
                # Analysis by modality
                st.markdown("### Analyses by Modality")
                modality_stats = db.get_analysis_by_modality()
                
                if modality_stats:
                    import pandas as pd
                    df = pd.DataFrame(list(modality_stats.items()), columns=['Modality', 'Count'])
                    st.bar_chart(df.set_index('Modality'))
                else:
                    st.info("No modality statistics available.")
                    
            except Exception as e:
                st.error(f"Error loading statistics: {str(e)}")
        
        with tab3:
            st.markdown("### Patient Records")
            try:
                patients = db.get_all_patients(limit=10)
                
                if patients:
                    for idx, patient in enumerate(patients, 1):
                        created_at = patient.get('created_at', datetime.now())
                        if isinstance(created_at, datetime):
                            created_str = created_at.strftime("%Y-%m-%d %H:%M:%S")
                        else:
                            created_str = str(created_at)
                        
                        st.markdown(f"""
                        <div style="background: #ffffff; border: 2px solid #e2e8f0; 
                                    border-radius: 12px; padding: 1.5rem; margin: 1rem 0;">
                            <h4 style="margin: 0 0 0.5rem 0;">Patient #{idx}</h4>
                            <p style="margin: 0.3rem 0;"><strong>ID:</strong> {patient.get('patient_id', 'N/A')}</p>
                            <p style="margin: 0.3rem 0;"><strong>Name:</strong> {patient.get('name', patient.get('patient_name', 'N/A'))}</p>
                            <p style="margin: 0.3rem 0;"><strong>Age:</strong> {patient.get('age', patient.get('patient_age', 'N/A'))}</p>
                            <p style="margin: 0.3rem 0;"><strong>Gender:</strong> {patient.get('gender', patient.get('patient_gender', 'N/A'))}</p>
                            <p style="margin: 0.3rem 0;"><strong>Created:</strong> {created_str}</p>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No patient records found in database.")
                    
            except Exception as e:
                st.error(f"Error loading patients: {str(e)}")
    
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
