"""
Medical Image Validation Module
================================

This module provides comprehensive validation for medical images:
1. Non-Medical Image Detection - Rejects random photos, selfies, screenshots
2. Modality Validation - Ensures uploaded image matches selected modality
3. Confidence Threshold - Prevents uncertain predictions
4. Image Quality Assessment - Ensures image is suitable for analysis

Author: MedVision AI Team
Version: 2.0
"""

import numpy as np
import cv2
import os
import urllib.request
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

try:
    import gdown  # Optional: only needed for Google Drive model URLs
except Exception:
    gdown = None

class ValidationStatus(Enum):
    """Validation result status codes."""
    VALID = "valid"
    INVALID_NOT_MEDICAL = "not_medical"
    INVALID_MODALITY_MISMATCH = "modality_mismatch"
    INVALID_LOW_QUALITY = "low_quality"
    INVALID_LOW_CONFIDENCE = "low_confidence"
    UNCERTAIN = "uncertain"


@dataclass
class ImageTypeResult:
    """Result of coarse image-type classification."""
    predicted_type: str
    confidence: float
    is_medical: bool
    details: Dict


@dataclass
class ValidationResult:
    """Container for validation results."""
    is_valid: bool
    status: ValidationStatus
    confidence: float
    message: str
    details: Dict
    should_proceed: bool  # Whether to proceed with prediction


class MedicalImageValidator:
    """
    Comprehensive medical image validation system.
    
    Validates:
    1. Whether image is a medical scan (not random photo)
    2. Whether image matches selected modality
    3. Image quality for analysis
    4. Prediction confidence thresholds
    """
    
    # Confidence thresholds - STRICT to reject non-medical and mismatched images
    MEDICAL_IMAGE_THRESHOLD = 55  # STRICT: Reject non-medical images (score must be >= 55)
    MODALITY_MATCH_THRESHOLD = 0.55  # STRICT: Reject mismatched modalities
    PREDICTION_CONFIDENCE_THRESHOLD = 0.70  # STRICT: Reject uncertain predictions (must be >= 70%)
    UNCERTAINTY_THRESHOLD = 0.70
    TYPE_CONFIDENCE_THRESHOLD = 0.58  # Minimum confidence for robust image-type assignment
    TYPE_MARGIN_THRESHOLD = 0.07  # Gap between top-1 and top-2 modality scores
    
    # Modality-specific characteristics
    MODALITY_FEATURES = {
        "Chest X-Ray": {
            "expected_grayscale": True,
            "typical_mean_intensity": (60, 180),
            "typical_std_intensity": (30, 80),
            "expected_edge_density": (0.03, 0.20),
            "aspect_ratio_range": (0.7, 1.4),
            "keywords": ["chest", "lung", "rib", "thorax", "xray", "x-ray"],
            "color_variance_max": 25,
            "dark_region_expected": True,  # Lungs appear dark
        },
        "Brain MRI": {
            "expected_grayscale": True,
            "typical_mean_intensity": (40, 160),
            "typical_std_intensity": (35, 90),
            "expected_edge_density": (0.02, 0.15),
            "aspect_ratio_range": (0.8, 1.25),
            "keywords": ["brain", "mri", "head", "cranial", "cerebral"],
            "color_variance_max": 20,
            "symmetry_expected": True,  # Brain is relatively symmetric
        },
        "CT Scan": {
            "expected_grayscale": True,
            "typical_mean_intensity": (50, 170),
            "typical_std_intensity": (40, 85),
            "expected_edge_density": (0.03, 0.18),
            "aspect_ratio_range": (0.85, 1.2),
            "keywords": ["ct", "scan", "computed", "tomography"],
            "color_variance_max": 20,
            "circular_boundary": True,  # CT often has circular FOV
        },
        "Dermoscopy": {
            "expected_grayscale": False,  # Dermoscopy is typically color
            "typical_mean_intensity": (80, 200),
            "typical_std_intensity": (30, 80),
            "expected_edge_density": (0.05, 0.30),
            "aspect_ratio_range": (0.7, 1.5),
            "keywords": ["skin", "lesion", "mole", "dermoscopy", "derma"],
            "color_variance_max": 60,  # More color variation allowed
            "has_central_lesion": True,
        },
        "Retinal Scan": {
            "expected_grayscale": False,  # Retinal images are often color
            "typical_mean_intensity": (60, 180),
            "typical_std_intensity": (40, 90),
            "expected_edge_density": (0.02, 0.15),
            "aspect_ratio_range": (0.8, 1.3),
            "keywords": ["retina", "fundus", "eye", "optic", "macula"],
            "color_variance_max": 50,
            "circular_region": True,  # Retinal images have circular FOV
        },
        "General": {
            "expected_grayscale": None,  # Can be either
            "typical_mean_intensity": (30, 220),
            "typical_std_intensity": (20, 100),
            "expected_edge_density": (0.02, 0.30),
            "aspect_ratio_range": (0.5, 2.0),
            "keywords": [],
            "color_variance_max": 40,
        }
    }
    
    # Non-medical image indicators
    NON_MEDICAL_INDICATORS = {
        "high_color_saturation": 0.4,  # Natural photos have high saturation
        "green_ratio_threshold": 0.08,  # Vegetation indicator
        "face_like_ratio": 0.15,  # Skin tone ratio threshold
        "text_edge_ratio": 0.35,  # Screenshots have lots of text edges
        "extreme_brightness": 0.2,  # Very bright images
    }
    
    def __init__(self):
        """Initialize the validator."""
        self.last_validation = None

    @staticmethod
    def normalize_modality_name(modality: str) -> str:
        """Normalize incoming modality names to the internal canonical set."""
        aliases = {
            "chest xray": "Chest X-Ray",
            "chest x-ray": "Chest X-Ray",
            "xray": "Chest X-Ray",
            "x-ray": "Chest X-Ray",
            "brain mri": "Brain MRI",
            "mri": "Brain MRI",
            "ct": "CT Scan",
            "ct scan": "CT Scan",
            "dermoscopy": "Dermoscopy",
            "retinal": "Retinal Scan",
            "retinal scan": "Retinal Scan",
            "fundus": "Retinal Scan",
        }
        key = (modality or "").strip().lower()
        return aliases.get(key, modality)

    def classify_image_type(self, image: np.ndarray) -> ImageTypeResult:
        """
        Classify uploaded input into one of supported medical modalities or non-medical.

        The classifier uses the existing modality validators as weak experts and
        aggregates their confidence to obtain the top modality.
        """
        med_check = self.validate_medical_image(image)
        med_score = float(med_check.details.get("medical_score", 0.0)) / 100.0

        # Non-medical images are rejected first, regardless of modality classifier output.
        if not med_check.should_proceed:
            return ImageTypeResult(
                predicted_type="Non-Medical",
                confidence=med_score,
                is_medical=False,
                details={
                    "source": "medical_quality_gate",
                    "medical_score": med_score,
                    "reasons": med_check.details.get("reasons", []),
                },
            )

        supported = ["Chest X-Ray", "Brain MRI", "CT Scan", "Retinal Scan", "Dermoscopy"]
        modality_scores: Dict[str, float] = {}
        for modality in supported:
            modality_result = self.validate_modality_match(image, modality)
            heuristic = float(modality_result.details.get("match_percentage", 0.0))
            modality_scores[modality] = heuristic

        predicted_type = max(modality_scores, key=modality_scores.get)
        confidence = float(modality_scores[predicted_type])
        sorted_scores = sorted(modality_scores.items(), key=lambda kv: kv[1], reverse=True)
        top1 = sorted_scores[0][1]
        top2 = sorted_scores[1][1] if len(sorted_scores) > 1 else 0.0
        margin = top1 - top2

        return ImageTypeResult(
            predicted_type=predicted_type,
            confidence=confidence,
            is_medical=True,
            details={
                "source": "heuristic",
                "low_confidence": confidence < self.TYPE_CONFIDENCE_THRESHOLD,
                "margin": margin,
                "medical_score": med_score,
                "modality_scores": modality_scores,
            },
        )
    
    def validate_medical_image(self, image: np.ndarray) -> ValidationResult:
        """
        Validate if the image is a medical scan.
        
        Args:
            image: RGB numpy array of the image
            
        Returns:
            ValidationResult with validation status
        """
        details = {}
        score = 0
        reasons = []
        
        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            is_color = True
            r, g, b = image[:,:,0], image[:,:,1], image[:,:,2]
            color_variance = float(np.std([np.mean(r), np.mean(g), np.mean(b)]))
        else:
            gray = image
            is_color = False
            color_variance = 0
        
        details['is_color'] = is_color
        details['color_variance'] = color_variance
        
        # ===== CHECK 1: Grayscale or Near-Grayscale =====
        # Medical images (X-ray, CT, MRI) are typically grayscale
        if not is_color or color_variance < 25:
            score += 20
            reasons.append("✓ Grayscale/near-grayscale (typical for medical imaging)")
        elif color_variance > 50:
            score -= 20
            reasons.append("✗ High color variance (unusual for most medical scans)")
        
        # ===== CHECK 2: Intensity Distribution =====
        mean_intensity = float(np.mean(gray))
        std_intensity = float(np.std(gray))
        details['mean_intensity'] = mean_intensity
        details['std_intensity'] = std_intensity
        
        # Medical images have specific intensity ranges
        if 40 < mean_intensity < 180:
            score += 15
            reasons.append("✓ Intensity range consistent with medical imaging")
        else:
            score -= 10
            reasons.append("✗ Unusual intensity distribution")
        
        # ===== CHECK 3: Histogram Analysis =====
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        hist_norm = hist / (hist.sum() + 1e-8)
        
        # Calculate entropy
        entropy = float(-np.sum(hist_norm[hist_norm > 0] * np.log2(hist_norm[hist_norm > 0] + 1e-10)))
        details['histogram_entropy'] = entropy
        
        # Medical images often have bimodal or specific histogram patterns
        if 5 < entropy < 7.5:
            score += 10
            reasons.append("✓ Histogram entropy consistent with medical imaging")
        
        # ===== CHECK 4: Edge Analysis =====
        edges = cv2.Canny(gray, 50, 150)
        edge_ratio = float(np.sum(edges > 0) / edges.size)
        details['edge_density'] = edge_ratio
        
        if 0.02 < edge_ratio < 0.25:
            score += 15
            reasons.append("✓ Edge density consistent with anatomical structures")
        elif edge_ratio > 0.35:
            score -= 15
            reasons.append("✗ Too many edges (may be text/screenshot)")
        
        # ===== CHECK 5: Aspect Ratio =====
        h, w = gray.shape
        aspect_ratio = max(h, w) / (min(h, w) + 1)
        details['aspect_ratio'] = aspect_ratio
        
        if aspect_ratio < 1.5:
            score += 10
            reasons.append("✓ Aspect ratio typical of medical scans")
        
        # ===== CHECK 6: Natural Scene Detection =====
        if is_color:
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            
            # Check for green (vegetation) - indicates natural photo
            green_mask = (hsv[:,:,0] > 35) & (hsv[:,:,0] < 85) & (hsv[:,:,1] > 50)
            green_ratio = float(np.sum(green_mask) / green_mask.size)
            details['green_ratio'] = green_ratio
            
            if green_ratio > 0.08:
                score -= 30
                reasons.append("✗ Natural colors detected (vegetation)")
            
            # Check for blue (sky)
            blue_mask = (hsv[:,:,0] > 100) & (hsv[:,:,0] < 130) & (hsv[:,:,1] > 50)
            blue_ratio = float(np.sum(blue_mask) / blue_mask.size)
            details['blue_ratio'] = blue_ratio
            
            if blue_ratio > 0.15:
                score -= 20
                reasons.append("✗ Sky-like colors detected")
            
            # Check for skin tones (selfies/portraits)
            skin_lower = np.array([0, 20, 70], dtype=np.uint8)
            skin_upper = np.array([20, 255, 255], dtype=np.uint8)
            skin_mask = cv2.inRange(hsv, skin_lower, skin_upper)
            skin_ratio = float(np.sum(skin_mask > 0) / skin_mask.size)
            details['skin_ratio'] = skin_ratio
            
            if skin_ratio > 0.25:
                score -= 25
                reasons.append("✗ High skin tone ratio (may be portrait/selfie)")
            
            # Check saturation (natural photos have high saturation)
            mean_saturation = float(np.mean(hsv[:,:,1]))
            details['mean_saturation'] = mean_saturation
            
            if mean_saturation > 100:
                score -= 15
                reasons.append("✗ High color saturation (unusual for medical)")
        
        # ===== CHECK 7: Resolution =====
        if h >= 200 and w >= 200:
            score += 10
            reasons.append("✓ Adequate resolution for analysis")
        else:
            score -= 10
            reasons.append("✗ Low resolution")
        
        # ===== CHECK 8: Uniform Background Check =====
        # Medical images often have dark backgrounds
        corner_regions = [
            gray[0:20, 0:20],
            gray[0:20, -20:],
            gray[-20:, 0:20],
            gray[-20:, -20:]
        ]
        corner_means = [np.mean(c) for c in corner_regions]
        corner_std = np.std(corner_means)
        details['corner_uniformity'] = float(corner_std)
        
        if corner_std < 30:
            score += 10
            reasons.append("✓ Uniform background (typical for medical scans)")
        
        # Normalize score to 0-100
        score = max(0, min(100, score + 50))
        details['medical_score'] = score
        details['reasons'] = reasons
        
        # Determine validation status
        if score >= self.MEDICAL_IMAGE_THRESHOLD:
            if score >= 60:
                return ValidationResult(
                    is_valid=True,
                    status=ValidationStatus.VALID,
                    confidence=score / 100,
                    message="✅ Image appears to be a valid medical scan",
                    details=details,
                    should_proceed=True
                )
            else:
                return ValidationResult(
                    is_valid=True,
                    status=ValidationStatus.UNCERTAIN,
                    confidence=score / 100,
                    message="⚠️ Image may be a medical scan, but confidence is low",
                    details=details,
                    should_proceed=True
                )
        else:
            return ValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID_NOT_MEDICAL,
                confidence=score / 100,
                message="This is not a medical image",
                details=details,
                should_proceed=False
            )
    
    def validate_modality_match(
        self, 
        image: np.ndarray, 
        selected_modality: str
    ) -> ValidationResult:
        """
        Validate if the uploaded image matches the selected modality.
        
        Args:
            image: RGB numpy array
            selected_modality: User-selected modality (e.g., "Chest X-Ray")
            
        Returns:
            ValidationResult indicating if modality matches
        """
        selected_modality = self.normalize_modality_name(selected_modality)

        if selected_modality not in self.MODALITY_FEATURES:
            selected_modality = "General"
        
        features = self.MODALITY_FEATURES[selected_modality]
        details = {}
        match_score = 0
        total_checks = 0
        mismatches = []
        matches = []
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            is_color = True
            r, g, b = image[:,:,0], image[:,:,1], image[:,:,2]
            color_variance = float(np.std([np.mean(r), np.mean(g), np.mean(b)]))
        else:
            gray = image
            is_color = False
            color_variance = 0
        
        # ===== CHECK 1: Grayscale Expectation =====
        if features['expected_grayscale'] is not None:
            total_checks += 1
            if features['expected_grayscale']:
                if not is_color or color_variance < features['color_variance_max']:
                    match_score += 1
                    matches.append(f"✓ Image is grayscale (expected for {selected_modality})")
                else:
                    mismatches.append(f"✗ Image is too colorful for {selected_modality}")
            else:
                # Color expected (e.g., Dermoscopy)
                if is_color and color_variance >= 10:
                    match_score += 1
                    matches.append(f"✓ Color image (expected for {selected_modality})")
        
        # ===== CHECK 2: Intensity Range =====
        mean_intensity = float(np.mean(gray))
        min_expected, max_expected = features['typical_mean_intensity']
        total_checks += 1
        
        if min_expected <= mean_intensity <= max_expected:
            match_score += 1
            matches.append(f"✓ Intensity range matches {selected_modality}")
        else:
            mismatches.append(f"✗ Intensity ({mean_intensity:.0f}) outside expected range for {selected_modality}")
        
        details['mean_intensity'] = mean_intensity
        
        # ===== CHECK 3: Edge Density =====
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.sum(edges > 0) / edges.size)
        min_edge, max_edge = features['expected_edge_density']
        total_checks += 1
        
        if min_edge <= edge_density <= max_edge:
            match_score += 1
            matches.append(f"✓ Edge density matches {selected_modality}")
        else:
            mismatches.append(f"✗ Edge density unusual for {selected_modality}")
        
        details['edge_density'] = edge_density
        
        # ===== CHECK 4: Aspect Ratio =====
        h, w = gray.shape
        aspect_ratio = max(h, w) / (min(h, w) + 1)
        min_ar, max_ar = features['aspect_ratio_range']
        total_checks += 1
        
        if min_ar <= aspect_ratio <= max_ar:
            match_score += 1
            matches.append(f"✓ Aspect ratio typical for {selected_modality}")
        
        details['aspect_ratio'] = aspect_ratio
        
        # ===== CHECK 5: Modality-Specific Features =====
        
        # Brain MRI symmetry check
        if selected_modality == "Brain MRI" and features.get('symmetry_expected'):
            total_checks += 1
            left_half = gray[:, :w//2]
            right_half = cv2.flip(gray[:, w//2:], 1)
            min_w = min(left_half.shape[1], right_half.shape[1])
            left_half = left_half[:, :min_w]
            right_half = right_half[:, :min_w]
            asymmetry = float(np.mean(np.abs(left_half.astype(float) - right_half.astype(float))))
            
            if asymmetry < 35:  # Relatively symmetric
                match_score += 1
                matches.append("✓ Image shows expected brain symmetry")
            else:
                mismatches.append("✗ Image lacks expected brain symmetry")
            
            details['asymmetry'] = asymmetry

            # Brain MRI slices usually have dark background around the head region.
            total_checks += 1
            corners = np.array([
                np.mean(gray[: max(8, h // 12), : max(8, w // 12)]),
                np.mean(gray[: max(8, h // 12), -max(8, w // 12):]),
                np.mean(gray[-max(8, h // 12):, : max(8, w // 12)]),
                np.mean(gray[-max(8, h // 12):, -max(8, w // 12):]),
            ], dtype=np.float32)
            center_patch = gray[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
            center_mean = float(np.mean(center_patch)) if center_patch.size else float(np.mean(gray))
            corner_mean = float(np.mean(corners))
            corner_to_center = corner_mean / (center_mean + 1e-6)

            # Accept when corners are substantially darker than center.
            if corner_to_center <= 0.70:
                match_score += 1
                matches.append("✓ Dark peripheral background consistent with MRI framing")
            else:
                mismatches.append("✗ Peripheral background not consistent with typical MRI slices")

            details['mri_corner_to_center_ratio'] = float(corner_to_center)
        
        # CT Scan circular boundary check
        if selected_modality == "CT Scan" and features.get('circular_boundary'):
            total_checks += 1
            # Check if corners are dark (circular FOV)
            corners = [
                np.mean(gray[0:30, 0:30]),
                np.mean(gray[0:30, -30:]),
                np.mean(gray[-30:, 0:30]),
                np.mean(gray[-30:, -30:])
            ]
            avg_corner = np.mean(corners)
            center_mean = np.mean(gray[h//3:2*h//3, w//3:2*w//3])
            
            if avg_corner < center_mean * 0.5:  # Corners darker than center
                match_score += 1
                matches.append("✓ Circular field of view detected (typical for CT)")
            
            details['corner_darkness'] = float(avg_corner)
        
        # Chest X-Ray dark lung regions
        if selected_modality == "Chest X-Ray" and features.get('dark_region_expected'):
            total_checks += 1
            # Lungs should appear as dark regions on sides
            left_region = gray[:, w//6:w//3]
            right_region = gray[:, 2*w//3:5*w//6]
            
            left_mean = np.mean(left_region)
            right_mean = np.mean(right_region)
            center_mean = np.mean(gray[:, w//3:2*w//3])
            
            # Lung regions should be darker than mediastinum
            if left_mean < center_mean * 0.9 and right_mean < center_mean * 0.9:
                match_score += 1
                matches.append("✓ Dark lung regions detected (typical for chest X-ray)")
            
            details['lung_darkness_ratio'] = float((left_mean + right_mean) / (2 * center_mean + 1))
        
        # Dermoscopy central lesion check
        if selected_modality == "Dermoscopy" and features.get('has_central_lesion'):
            total_checks += 1
            center_region = gray[h//4:3*h//4, w//4:3*w//4]
            border_region = np.concatenate([
                gray[0:h//4, :].flatten(),
                gray[3*h//4:, :].flatten(),
                gray[:, 0:w//4].flatten(),
                gray[:, 3*w//4:].flatten()
            ])
            
            center_std = np.std(center_region)
            border_std = np.std(border_region)
            
            # Central region should have more variation (lesion)
            if center_std > border_std * 0.8:
                match_score += 1
                matches.append("✓ Central lesion pattern detected")
        
        # Retinal circular region check
        if selected_modality == "Retinal Scan" and features.get('circular_region'):
            total_checks += 1
            # Check for circular bright region (optic disc area)
            _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
            bright_ratio = np.sum(binary > 0) / binary.size
            
            if 0.01 < bright_ratio < 0.15:  # Small bright region (optic disc)
                match_score += 1
                matches.append("✓ Retinal structure patterns detected")
        
        # Calculate match percentage
        if total_checks > 0:
            match_percentage = match_score / total_checks
        else:
            match_percentage = 0.5
        
        details['match_score'] = match_score
        details['total_checks'] = total_checks
        details['match_percentage'] = match_percentage
        details['matches'] = matches
        details['mismatches'] = mismatches
        
        # Determine result - STRICT: reject if below threshold
        if match_percentage >= self.MODALITY_MATCH_THRESHOLD:
            return ValidationResult(
                is_valid=True,
                status=ValidationStatus.VALID,
                confidence=match_percentage,
                message=f"✅ Image appears consistent with {selected_modality}",
                details=details,
                should_proceed=True
            )
        elif match_percentage >= 0.45:
            # Borderline match is treated as mismatch to avoid random predictions.
            return ValidationResult(
                is_valid=False,
                status=ValidationStatus.UNCERTAIN,
                confidence=match_percentage,
                message="Uploaded image does not match selected category",
                details=details,
                should_proceed=False
            )
        else:
            # STRICT: Below 45% - reject completely
            return ValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID_MODALITY_MISMATCH,
                confidence=match_percentage,
                message="Uploaded image does not match selected category",
                details=details,
                should_proceed=False
            )
    
    def validate_prediction_confidence(
        self,
        confidence: float,
        modality: str
    ) -> ValidationResult:
        """
        Validate if prediction confidence is high enough.
        
        Args:
            confidence: Model prediction confidence (0-1)
            modality: Selected modality
            
        Returns:
            ValidationResult for confidence check
        """
        details = {
            'confidence': confidence,
            'threshold': self.PREDICTION_CONFIDENCE_THRESHOLD,
            'uncertainty_threshold': self.UNCERTAINTY_THRESHOLD
        }
        
        if confidence >= self.PREDICTION_CONFIDENCE_THRESHOLD:
            return ValidationResult(
                is_valid=True,
                status=ValidationStatus.VALID,
                confidence=confidence,
                message="✅ Prediction confidence is acceptable",
                details=details,
                should_proceed=True
            )
        else:
            # STRICT: Below 70% - reject completely
            return ValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID_LOW_CONFIDENCE,
                confidence=confidence,
                message="Prediction not reliable",
                details=details,
                should_proceed=False
            )
    
    def validate_image_quality(self, image: np.ndarray) -> ValidationResult:
        """
        Validate if image quality is sufficient for analysis.
        
        Args:
            image: RGB numpy array
            
        Returns:
            ValidationResult for quality check
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        h, w = gray.shape
        details = {}
        quality_score = 0.5
        issues = []
        
        # Resolution check
        if h >= 200 and w >= 200:
            quality_score += 0.15
        else:
            issues.append("Low resolution")
            quality_score -= 0.15
        
        details['resolution'] = (w, h)
        
        # Contrast check
        std_intensity = np.std(gray)
        if std_intensity > 30:
            quality_score += 0.15
        else:
            issues.append("Low contrast")
            quality_score -= 0.1
        
        details['contrast'] = float(std_intensity)
        
        # Brightness check
        mean_intensity = np.mean(gray)
        if 30 < mean_intensity < 220:
            quality_score += 0.1
        else:
            issues.append("Unusual brightness")
            quality_score -= 0.1
        
        details['brightness'] = float(mean_intensity)
        
        # Sharpness check (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var > 100:
            quality_score += 0.1
        else:
            issues.append("Image may be blurry")
            quality_score -= 0.1
        
        details['sharpness'] = float(laplacian_var)
        details['issues'] = issues
        details['quality_score'] = min(1.0, max(0.0, quality_score))
        
        if quality_score >= 0.6:
            return ValidationResult(
                is_valid=True,
                status=ValidationStatus.VALID,
                confidence=quality_score,
                message="✅ Image quality is acceptable for analysis",
                details=details,
                should_proceed=True
            )
        elif quality_score >= 0.4:
            return ValidationResult(
                is_valid=True,
                status=ValidationStatus.UNCERTAIN,
                confidence=quality_score,
                message="⚠️ Image quality is suboptimal. Results may be less accurate.",
                details=details,
                should_proceed=True
            )
        else:
            return ValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID_LOW_QUALITY,
                confidence=quality_score,
                message="❌ Image quality too low for reliable analysis",
                details=details,
                should_proceed=False
            )
    
    def full_validation(
        self, 
        image: np.ndarray, 
        selected_modality: str
    ) -> Dict[str, ValidationResult]:
        """
        Perform complete validation pipeline.
        
        Args:
            image: RGB numpy array
            selected_modality: User-selected modality
            
        Returns:
            Dict with all validation results
        """
        results = {}
        
        selected_modality = self.normalize_modality_name(selected_modality)

        # 1. Explicit image type classification
        image_type_result = self.classify_image_type(image)
        if not image_type_result.is_medical:
            results['medical_check'] = ValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID_NOT_MEDICAL,
                confidence=image_type_result.confidence,
                message="This is not a medical image",
                details=image_type_result.details,
                should_proceed=False
            )
            results['image_type_check'] = ValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID_NOT_MEDICAL,
                confidence=image_type_result.confidence,
                message="This is not a medical image",
                details={
                    "predicted_type": image_type_result.predicted_type,
                    **image_type_result.details,
                },
                should_proceed=False
            )
            return results

        results['image_type_check'] = ValidationResult(
            is_valid=True,
            status=ValidationStatus.VALID if image_type_result.confidence >= self.TYPE_CONFIDENCE_THRESHOLD else ValidationStatus.UNCERTAIN,
            confidence=image_type_result.confidence,
            message=(
                f"✅ Detected image type: {image_type_result.predicted_type}"
                if image_type_result.confidence >= self.TYPE_CONFIDENCE_THRESHOLD
                else "⚠️ Medical image detected; exact image type confidence is low"
            ),
            details={
                "predicted_type": image_type_result.predicted_type,
                **image_type_result.details,
            },
            should_proceed=True,
        )

        # 2. Check if medical image (already satisfied when classification reaches this point)
        results['medical_check'] = self.validate_medical_image(image)
        
        if not results['medical_check'].should_proceed:
            return results  # Stop here if not medical

        # 3. Strict category enforcement using CLIP-predicted modality.
        predicted_type = results['image_type_check'].details.get('predicted_type', '')
        supported_modalities = {
            'Chest X-Ray',
            'Brain MRI',
            'CT Scan',
            'Dermoscopy',
            'Retinal Scan',
        }
        if predicted_type in supported_modalities and predicted_type != selected_modality:
            results['modality_check'] = ValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID_MODALITY_MISMATCH,
                confidence=results['image_type_check'].confidence,
                message="Uploaded image does not match selected category",
                details={
                    'selected_modality': selected_modality,
                    'predicted_type': predicted_type,
                    'source': 'clip',
                    'classifier_details': results['image_type_check'].details,
                },
                should_proceed=False,
            )
            return results

        # Extra strict guard using CLIP modality scores when available.
        clip_scores = results['image_type_check'].details.get('clip_scores', {}) or {}
        if isinstance(clip_scores, dict) and clip_scores:
            best_clip_modality = max(clip_scores, key=clip_scores.get)
            best_clip_score = float(clip_scores.get(best_clip_modality, 0.0))
            selected_clip_score = float(clip_scores.get(selected_modality, 0.0))

            if best_clip_modality != selected_modality and selected_clip_score < 0.20 and best_clip_score >= 0.30:
                results['modality_check'] = ValidationResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID_MODALITY_MISMATCH,
                    confidence=max(0.0, best_clip_score - selected_clip_score),
                    message="Uploaded image does not match selected category",
                    details={
                        'selected_modality': selected_modality,
                        'predicted_type': best_clip_modality,
                        'source': 'clip_guard',
                        'selected_clip_score': selected_clip_score,
                        'best_clip_score': best_clip_score,
                        'clip_scores': clip_scores,
                    },
                    should_proceed=False,
                )
                return results

        # 4. Check modality match
        results['modality_check'] = self.validate_modality_match(image, selected_modality)
        
        # 5. Check image quality
        results['quality_check'] = self.validate_image_quality(image)
        
        return results
    
    def get_validation_summary(self, results: Dict[str, ValidationResult]) -> Tuple[bool, str, List[str]]:
        """
        Get summary of all validation results.
        
        Args:
            results: Dict of ValidationResults from full_validation
            
        Returns:
            Tuple of (should_proceed, summary_message, list_of_warnings)
        """
        should_proceed = True
        warnings = []
        errors = []
        
        for check_name, result in results.items():
            if not result.should_proceed:
                should_proceed = False
                errors.append(result.message)
            elif result.status == ValidationStatus.UNCERTAIN:
                warnings.append(result.message)
        
        if not should_proceed:
            summary = "❌ Validation failed: " + "; ".join(errors)
        elif warnings:
            summary = "⚠️ Validation passed with warnings"
        else:
            summary = "✅ All validations passed"
        
        return should_proceed, summary, warnings + errors


# Modality to Model/Dataset mapping
# IMPORTANT: Class names are in ALPHABETICAL ORDER as per Keras ImageDataGenerator default
MODALITY_MODEL_MAPPING = {
    "Chest X-Ray": {
        "model_files": [
            "models/chest_x-ray_model.keras",  # Primary model (with hyphen)
            "models/chest_model.h5",          # Deployment alias
        ],
        "class_names": ["ABNORMAL", "NORMAL"],  # Alphabetical order
        "datasets": ["chest_x-ray"],
        "preprocessing": {
            "target_size": (224, 224),
            "color_mode": "grayscale",
            "normalize": True,
            "apply_clahe": True
        }
    },
    "Brain MRI": {
        "model_files": [
            "models/brain_mri_model.keras",  # Primary model
            "models/brain_model.h5",         # Deployment alias
        ],
        "class_names": ["NO_TUMOR", "TUMOR"],  # Alphabetical order
        "datasets": ["brain_mri"],
        "preprocessing": {
            "target_size": (224, 224),
            "color_mode": "grayscale",
            "normalize": True,
            "apply_clahe": True
        }
    },
    "CT Scan": {
        "model_files": [
            "models/ct_scan_model.keras",  # Primary model
            "models/ct_model.h5",          # Deployment alias
        ],
        "class_names": ["ABNORMAL", "NORMAL"],  # Alphabetical order
        "datasets": ["ct_scan"],
        "preprocessing": {
            "target_size": (224, 224),
            "color_mode": "grayscale",
            "normalize": True,
            "apply_clahe": True
        }
    },
    "Dermoscopy": {
        "model_files": [
            "models/dermoscopy_model.keras",  # Primary model
            "models/dermoscopy_model.h5",     # Deployment alias
        ],
        "class_names": ["BENIGN", "MALIGNANT"],  # Alphabetical order
        "datasets": ["dermoscopy"],
        "preprocessing": {
            "target_size": (224, 224),
            "color_mode": "rgb",
            "normalize": True,
            "apply_clahe": False  # Color images don't use CLAHE
        }
    },
    "Retinal Scan": {
        "model_files": [
            "models/retinal_scan_model.keras",  # Primary model (with underscore)
            "models/retinal_model.h5",          # Deployment alias
        ],
        "class_names": ["DR", "NO_DR"],  # Alphabetical order
        "datasets": ["retinal_scan"],
        "preprocessing": {
            "target_size": (224, 224),
            "color_mode": "rgb",
            "normalize": True,
            "apply_clahe": False
        }
    },
    "General": {
        "model_files": [],  # No general model - must select specific modality
        "class_names": ["ABNORMAL", "NORMAL"],
        "datasets": [],
        "preprocessing": {
            "target_size": (224, 224),
            "color_mode": "rgb",
            "normalize": True,
            "apply_clahe": True
        }
    }
}


MODEL_URL_ENV_BY_MODALITY = {
    "Chest X-Ray": "MODEL_URL_CHEST",
    "Brain MRI": "MODEL_URL_BRAIN",
    "CT Scan": "MODEL_URL_CT",
    "Dermoscopy": "MODEL_URL_DERMOSCOPY",
    "Retinal Scan": "MODEL_URL_RETINAL",
}


def _download_file(url: str, destination_path: str) -> bool:
    """Download a model file from Google Drive or direct URL."""
    os.makedirs(os.path.dirname(destination_path), exist_ok=True)

    try:
        if "drive.google.com" in url:
            if gdown is None:
                print("❌ gdown not installed; cannot download Google Drive model URL.")
                return False
            gdown.download(url, destination_path, quiet=False, fuzzy=True)
        else:
            urllib.request.urlretrieve(url, destination_path)

        return os.path.exists(destination_path) and os.path.getsize(destination_path) > 0
    except Exception as e:
        print(f"❌ Model download failed: {e}")
        return False


def _ensure_model_available(modality: str, candidate_paths: List[str]) -> Optional[str]:
    """
    Ensure at least one model for a modality exists locally.

    Download behavior:
    1) Uses modality-level env URL, e.g., MODEL_URL_BRAIN
    2) Falls back to MODEL_URL_<filename_without_ext_upper>
       e.g., MODEL_URL_BRAIN_MRI_MODEL
    """
    # If already available, return immediately.
    for p in candidate_paths:
        if os.path.exists(p):
            return p

    # Try download to the first candidate path.
    if not candidate_paths:
        return None

    target_path = candidate_paths[0]
    filename = os.path.basename(target_path)
    filename_env = f"MODEL_URL_{os.path.splitext(filename)[0].upper().replace('-', '_')}"
    modality_env = MODEL_URL_ENV_BY_MODALITY.get(modality)

    download_url = None
    if modality_env:
        download_url = os.getenv(modality_env)
    if not download_url:
        download_url = os.getenv(filename_env)

    if not download_url:
        return None

    print(f"⬇️ Downloading model for {modality} to {target_path}")
    ok = _download_file(download_url, target_path)
    if ok:
        print(f"✅ Downloaded model: {target_path}")
        return target_path

    return None


def get_model_for_modality(modality: str) -> Tuple[Optional[str], List[str], Dict]:
    """
    Get the appropriate model and settings for a modality.
    
    Args:
        modality: Selected modality name
        
    Returns:
        Tuple of (model_path or None, class_names, preprocessing_config)
    """
    if modality not in MODALITY_MODEL_MAPPING:
        modality = "General"
    
    config = MODALITY_MODEL_MAPPING[modality]
    
    # Resolve relative candidates under project root.
    candidate_paths = []
    for model_file in config['model_files']:
        candidate_path = model_file
        if not os.path.isabs(candidate_path):
            candidate_path = os.path.join(PROJECT_ROOT, candidate_path)
        candidate_paths.append(candidate_path)

    # Find local model first, otherwise auto-download if URL configured.
    model_path = _ensure_model_available(modality, candidate_paths)
    
    return model_path, config['class_names'], config['preprocessing']


def check_model_availability(modality: str) -> Tuple[bool, str]:
    """
    Check if a trained model exists for the selected modality.
    
    Args:
        modality: Selected modality
        
    Returns:
        Tuple of (is_available, message)
    """
    model_path, _, _ = get_model_for_modality(modality)

    if model_path:
        return True, f"✅ Local model available for {modality}"

    return False, f"❌ No trained model found for {modality}."


# Convenience function for quick validation
def validate_upload(image: np.ndarray, modality: str) -> Tuple[bool, str, Dict]:
    """
    Quick validation function for uploaded images.
    
    Args:
        image: RGB numpy array
        modality: Selected modality
        
    Returns:
        Tuple of (should_proceed, message, details)
    """
    validator = MedicalImageValidator()
    results = validator.full_validation(image, modality)
    should_proceed, summary, warnings = validator.get_validation_summary(results)
    
    details = {
        'medical_valid': results.get('medical_check', ValidationResult(False, ValidationStatus.INVALID_NOT_MEDICAL, 0, "", {}, False)).is_valid,
        'modality_match': results.get('modality_check', ValidationResult(False, ValidationStatus.INVALID_MODALITY_MISMATCH, 0, "", {}, False)).is_valid,
        'quality_ok': results.get('quality_check', ValidationResult(False, ValidationStatus.INVALID_LOW_QUALITY, 0, "", {}, False)).is_valid,
        'warnings': warnings,
        'full_results': results
    }
    
    return should_proceed, summary, details
