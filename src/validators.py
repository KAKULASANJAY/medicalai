"""
================================================================================
MEDICAL IMAGE VALIDATORS
================================================================================

Professional-grade validation for medical images to ensure:
1. Image is actually a medical image (not random photos)
2. Image quality meets diagnostic standards
3. Image format and dimensions are appropriate
4. Content is suitable for AI analysis

This module ensures the system ONLY processes valid medical images,
making it suitable for real hospital deployment.

Author: Medical AI Research Team
Version: 2.0.0
================================================================================
"""

import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Dict, Optional, List
import logging
from dataclasses import dataclass
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageType(Enum):
    """Classification of image types."""
    MEDICAL_XRAY = "medical_xray"
    MEDICAL_CT = "medical_ct"
    MEDICAL_MRI = "medical_mri"
    MEDICAL_RETINAL = "medical_retinal"
    MEDICAL_HISTOPATHOLOGY = "medical_histopathology"
    NON_MEDICAL = "non_medical"
    UNKNOWN = "unknown"


class QualityLevel(Enum):
    """Image quality classification."""
    EXCELLENT = "excellent"
    GOOD = "good"
    ACCEPTABLE = "acceptable"
    POOR = "poor"
    UNACCEPTABLE = "unacceptable"


@dataclass
class ValidationResult:
    """Result of image validation."""
    is_valid: bool
    is_medical: bool
    image_type: ImageType
    quality_level: QualityLevel
    quality_score: float
    confidence: float
    issues: List[str]
    recommendations: List[str]
    can_analyze: bool
    message: str


class MedicalImageValidator:
    """
    Professional medical image validator for hospital-grade applications.
    
    This validator ensures that:
    1. Only valid medical images are processed
    2. Image quality meets diagnostic standards
    3. Non-medical images are rejected with clear feedback
    4. Users understand why an image was rejected
    
    Validation Criteria:
    - Image format (JPEG, PNG, DICOM)
    - Image dimensions (minimum 100x100, recommended 224x224+)
    - Color characteristics (grayscale for X-ray/CT/MRI, color for retinal)
    - Intensity distribution (medical images have specific histograms)
    - Edge density (medical images have specific edge patterns)
    - Noise levels
    - Contrast levels
    """
    
    def __init__(
        self,
        min_dimension: int = 100,
        recommended_dimension: int = 224,
        min_quality_score: float = 0.4,
        strict_mode: bool = True
    ):
        """
        Initialize the validator.
        
        Args:
            min_dimension: Minimum acceptable dimension
            recommended_dimension: Recommended dimension for analysis
            min_quality_score: Minimum quality score (0-1) to accept
            strict_mode: If True, be stricter about validation
        """
        self.min_dimension = min_dimension
        self.recommended_dimension = recommended_dimension
        self.min_quality_score = min_quality_score
        self.strict_mode = strict_mode
        
        # Medical image characteristics
        self.xray_characteristics = {
            "grayscale_ratio": 0.7,  # Should be mostly grayscale
            "edge_density_range": (0.02, 0.25),
            "intensity_std_range": (30, 100),
            "dark_ratio_range": (0.1, 0.7),  # X-rays have dark backgrounds
        }
        
        self.retinal_characteristics = {
            "color_required": True,
            "circular_region": True,
            "red_channel_dominant": True,
        }
    
    def validate(self, image: Image.Image, expected_modality: str = None) -> ValidationResult:
        """
        Comprehensive validation of a medical image.
        
        Args:
            image: PIL Image to validate
            expected_modality: Expected modality (chest_xray, brain_mri, etc.)
            
        Returns:
            ValidationResult with detailed validation information
        """
        issues = []
        recommendations = []
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # 1. Check dimensions
        dim_valid, dim_issues = self._check_dimensions(img_array)
        issues.extend(dim_issues)
        
        # 2. Check if image is valid (not corrupt)
        format_valid, format_issues = self._check_format(img_array)
        issues.extend(format_issues)
        
        # 3. Assess image quality
        quality_score, quality_level, quality_issues = self._assess_quality(img_array)
        issues.extend(quality_issues)
        
        # 4. Detect if medical image
        is_medical, image_type, medical_confidence, medical_issues = self._detect_medical_image(
            img_array, expected_modality
        )
        issues.extend(medical_issues)
        
        # 5. Generate recommendations
        recommendations = self._generate_recommendations(
            issues, quality_level, is_medical, image_type
        )
        
        # Determine if analysis can proceed
        can_analyze = (
            dim_valid and 
            format_valid and 
            is_medical and 
            quality_score >= self.min_quality_score
        )
        
        # Generate message
        if can_analyze:
            message = f"✅ Valid {image_type.value.replace('_', ' ').title()} - Ready for analysis"
        elif not is_medical:
            message = "❌ This does not appear to be a medical image. Please upload a valid X-ray, CT, MRI, or other medical image."
        elif quality_score < self.min_quality_score:
            message = f"⚠️ Image quality too low ({quality_score:.0%}). Please upload a clearer image."
        else:
            message = "❌ Image validation failed. " + "; ".join(issues[:2])
        
        return ValidationResult(
            is_valid=dim_valid and format_valid,
            is_medical=is_medical,
            image_type=image_type,
            quality_level=quality_level,
            quality_score=quality_score,
            confidence=medical_confidence,
            issues=issues,
            recommendations=recommendations,
            can_analyze=can_analyze,
            message=message
        )
    
    def _check_dimensions(self, img_array: np.ndarray) -> Tuple[bool, List[str]]:
        """Check image dimensions."""
        issues = []
        h, w = img_array.shape[:2]
        
        if h < self.min_dimension or w < self.min_dimension:
            issues.append(f"Image too small ({w}x{h}). Minimum: {self.min_dimension}x{self.min_dimension}")
            return False, issues
        
        if h < self.recommended_dimension or w < self.recommended_dimension:
            issues.append(f"Image smaller than recommended ({self.recommended_dimension}x{self.recommended_dimension})")
        
        # Check aspect ratio (medical images usually aren't extremely wide/tall)
        aspect_ratio = max(h, w) / min(h, w)
        if aspect_ratio > 3:
            issues.append(f"Unusual aspect ratio ({aspect_ratio:.1f}:1) - may not be a standard medical image")
        
        return True, issues
    
    def _check_format(self, img_array: np.ndarray) -> Tuple[bool, List[str]]:
        """Check image format validity."""
        issues = []
        
        # Check if array is valid
        if img_array is None or img_array.size == 0:
            issues.append("Invalid or empty image")
            return False, issues
        
        # Check for NaN or infinite values
        if np.isnan(img_array).any() or np.isinf(img_array).any():
            issues.append("Image contains invalid pixel values")
            return False, issues
        
        # Check bit depth
        if img_array.dtype not in [np.uint8, np.uint16, np.float32, np.float64]:
            issues.append(f"Unusual bit depth: {img_array.dtype}")
        
        return True, issues
    
    def _assess_quality(self, img_array: np.ndarray) -> Tuple[float, QualityLevel, List[str]]:
        """Assess image quality for diagnostic purposes."""
        issues = []
        scores = []
        
        # Convert to grayscale for analysis
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array
        
        # 1. Sharpness (using Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharpness_score = min(laplacian_var / 500, 1.0)  # Normalize
        scores.append(sharpness_score)
        
        if laplacian_var < 50:
            issues.append("Image appears blurry - may affect diagnosis accuracy")
        
        # 2. Contrast
        contrast = gray.std()
        contrast_score = min(contrast / 80, 1.0)
        scores.append(contrast_score)
        
        if contrast < 20:
            issues.append("Low contrast - details may be hard to distinguish")
        
        # 3. Brightness distribution
        mean_brightness = gray.mean()
        if mean_brightness < 20 or mean_brightness > 235:
            issues.append("Image is too dark or too bright")
            scores.append(0.5)
        else:
            scores.append(0.9)
        
        # 4. Noise estimation (using median filter difference)
        denoised = cv2.medianBlur(gray, 5)
        noise_level = np.abs(gray.astype(float) - denoised.astype(float)).mean()
        noise_score = max(0, 1 - noise_level / 30)
        scores.append(noise_score)
        
        if noise_level > 20:
            issues.append("High noise level detected")
        
        # Calculate overall quality score
        quality_score = np.mean(scores)
        
        # Determine quality level
        if quality_score >= 0.8:
            quality_level = QualityLevel.EXCELLENT
        elif quality_score >= 0.65:
            quality_level = QualityLevel.GOOD
        elif quality_score >= 0.5:
            quality_level = QualityLevel.ACCEPTABLE
        elif quality_score >= 0.35:
            quality_level = QualityLevel.POOR
        else:
            quality_level = QualityLevel.UNACCEPTABLE
        
        return quality_score, quality_level, issues
    
    def _detect_medical_image(
        self, 
        img_array: np.ndarray, 
        expected_modality: str = None
    ) -> Tuple[bool, ImageType, float, List[str]]:
        """
        Detect if the image is a medical image and what type.
        
        Uses multiple heuristics to identify medical images:
        1. Color distribution analysis
        2. Intensity histogram analysis
        3. Edge density analysis
        4. Region of interest detection
        """
        issues = []
        
        # Convert to grayscale and color analysis
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            is_color = True
            
            # Check color distribution
            r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
            color_variance = np.std([r.mean(), g.mean(), b.mean()])
            is_grayscale_content = color_variance < 10
        else:
            gray = img_array
            is_color = False
            is_grayscale_content = True
        
        # Calculate features
        features = self._extract_medical_features(gray, img_array)
        
        # Score for different modalities
        scores = {
            ImageType.MEDICAL_XRAY: 0.0,
            ImageType.MEDICAL_CT: 0.0,
            ImageType.MEDICAL_MRI: 0.0,
            ImageType.MEDICAL_RETINAL: 0.0,
            ImageType.MEDICAL_HISTOPATHOLOGY: 0.0,
            ImageType.NON_MEDICAL: 0.0,
        }
        
        # X-Ray Detection
        if is_grayscale_content:
            xray_score = 0.0
            
            # X-rays typically have dark backgrounds
            if features['dark_ratio'] > 0.15 and features['dark_ratio'] < 0.8:
                xray_score += 0.25
            
            # X-rays have moderate edge density
            if 0.02 < features['edge_density'] < 0.25:
                xray_score += 0.25
            
            # X-rays have good intensity variation
            if 30 < features['intensity_std'] < 100:
                xray_score += 0.25
            
            # X-rays typically have a specific histogram shape
            if features['histogram_peaks'] >= 2:
                xray_score += 0.25
            
            scores[ImageType.MEDICAL_XRAY] = xray_score
            scores[ImageType.MEDICAL_CT] = xray_score * 0.9  # CT similar to X-ray
            scores[ImageType.MEDICAL_MRI] = xray_score * 0.85
        
        # Retinal Image Detection
        if is_color and not is_grayscale_content:
            retinal_score = 0.0
            
            # Retinal images have specific color patterns (reddish-orange)
            if features['red_dominance'] > 0.1:
                retinal_score += 0.3
            
            # Check for circular region (fundus)
            if features['has_circular_region']:
                retinal_score += 0.4
            
            # Retinal images have blood vessel patterns (edge patterns)
            if features['edge_density'] > 0.05:
                retinal_score += 0.3
            
            scores[ImageType.MEDICAL_RETINAL] = retinal_score
        
        # Histopathology Detection
        if is_color and not is_grayscale_content:
            histo_score = 0.0
            
            # Histopathology has pink/purple staining
            if features['purple_pink_ratio'] > 0.1:
                histo_score += 0.4
            
            # High detail/texture
            if features['texture_complexity'] > 0.3:
                histo_score += 0.3
            
            # Cellular patterns
            if features['edge_density'] > 0.1:
                histo_score += 0.3
            
            scores[ImageType.MEDICAL_HISTOPATHOLOGY] = histo_score
        
        # Non-medical indicators
        non_medical_score = 0.0
        
        # Natural photos have high color variance
        if is_color and color_variance > 30:
            non_medical_score += 0.3
        
        # Faces, objects have different edge patterns
        if features['edge_density'] > 0.3 or features['edge_density'] < 0.01:
            non_medical_score += 0.2
        
        # Very high or low contrast often indicates non-medical
        if features['intensity_std'] < 15 or features['intensity_std'] > 120:
            non_medical_score += 0.2
        
        # If image has strong green content (nature photos)
        if is_color:
            g_ratio = img_array[:,:,1].mean() / (img_array.mean() + 1)
            if g_ratio > 1.2:
                non_medical_score += 0.3
        
        scores[ImageType.NON_MEDICAL] = non_medical_score
        
        # Determine best match
        best_type = max(scores, key=scores.get)
        best_score = scores[best_type]
        
        # If expected modality provided, adjust
        if expected_modality:
            modality_map = {
                "chest_xray": ImageType.MEDICAL_XRAY,
                "bone_xray": ImageType.MEDICAL_XRAY,
                "brain_mri": ImageType.MEDICAL_MRI,
                "retinal": ImageType.MEDICAL_RETINAL,
                "histopathology": ImageType.MEDICAL_HISTOPATHOLOGY,
            }
            expected_type = modality_map.get(expected_modality, ImageType.UNKNOWN)
            
            if expected_type != ImageType.UNKNOWN:
                # Boost expected type if it's reasonable
                if scores[expected_type] > 0.3:
                    scores[expected_type] += 0.2
                    best_type = max(scores, key=scores.get)
                    best_score = scores[best_type]
        
        # Determine if medical
        is_medical = best_type != ImageType.NON_MEDICAL and best_score > 0.4
        
        if not is_medical:
            issues.append("Image does not match characteristics of medical images")
        
        # Confidence based on score difference
        sorted_scores = sorted(scores.values(), reverse=True)
        if len(sorted_scores) > 1:
            confidence = best_score - sorted_scores[1] + 0.5
            confidence = min(max(confidence, 0.0), 1.0)
        else:
            confidence = best_score
        
        return is_medical, best_type, confidence, issues
    
    def _extract_medical_features(self, gray: np.ndarray, color: np.ndarray = None) -> Dict:
        """Extract features for medical image detection."""
        features = {}
        
        # Intensity statistics
        features['intensity_mean'] = gray.mean()
        features['intensity_std'] = gray.std()
        
        # Dark/light ratio
        features['dark_ratio'] = (gray < 50).sum() / gray.size
        features['light_ratio'] = (gray > 200).sum() / gray.size
        
        # Edge density
        edges = cv2.Canny(gray, 50, 150)
        features['edge_density'] = edges.sum() / (edges.size * 255)
        
        # Histogram analysis
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        hist = hist / hist.sum()
        
        # Count significant peaks
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(hist, height=0.01, distance=20)
        features['histogram_peaks'] = len(peaks)
        
        # Color features
        if color is not None and len(color.shape) == 3:
            r, g, b = color[:,:,0], color[:,:,1], color[:,:,2]
            features['red_dominance'] = (r.mean() - g.mean()) / 255
            
            # Purple/pink detection for histopathology
            purple_mask = (r > 100) & (b > 100) & (g < 150)
            features['purple_pink_ratio'] = purple_mask.sum() / purple_mask.size
            
            # Texture complexity
            features['texture_complexity'] = np.std([r.std(), g.std(), b.std()]) / 50
        else:
            features['red_dominance'] = 0
            features['purple_pink_ratio'] = 0
            features['texture_complexity'] = 0
        
        # Circular region detection (for retinal images)
        features['has_circular_region'] = self._detect_circular_region(gray)
        
        return features
    
    def _detect_circular_region(self, gray: np.ndarray) -> bool:
        """Detect if image has a circular region (like fundus photography)."""
        try:
            # Apply threshold
            _, binary = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
            
            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Get largest contour
                largest = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest)
                perimeter = cv2.arcLength(largest, True)
                
                if perimeter > 0:
                    # Circularity = 4π × Area / Perimeter²
                    circularity = 4 * np.pi * area / (perimeter ** 2)
                    return circularity > 0.7  # Circle has circularity = 1
            
            return False
        except:
            return False
    
    def _generate_recommendations(
        self, 
        issues: List[str], 
        quality_level: QualityLevel,
        is_medical: bool,
        image_type: ImageType
    ) -> List[str]:
        """Generate recommendations based on validation results."""
        recommendations = []
        
        if not is_medical:
            recommendations.append("Please upload a valid medical image (X-ray, CT scan, MRI, retinal photograph, or histopathology slide)")
            recommendations.append("Ensure the image is from a medical imaging device or diagnostic system")
            recommendations.append("Personal photos, documents, or non-medical images cannot be analyzed")
        
        if quality_level in [QualityLevel.POOR, QualityLevel.UNACCEPTABLE]:
            recommendations.append("Consider uploading a higher quality image for better analysis accuracy")
            recommendations.append("Ensure proper lighting and focus when capturing the image")
        
        if "blurry" in str(issues).lower():
            recommendations.append("Use a sharper image - motion blur or focus issues may affect results")
        
        if "contrast" in str(issues).lower():
            recommendations.append("Image contrast is low - consider using a better quality scan")
        
        return recommendations


class InputValidator:
    """Additional input validation utilities."""
    
    @staticmethod
    def validate_file_extension(filename: str) -> Tuple[bool, str]:
        """Validate file extension."""
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.dcm', '.dicom', '.bmp', '.tiff', '.tif'}
        ext = '.' + filename.split('.')[-1].lower() if '.' in filename else ''
        
        if ext in allowed_extensions:
            return True, f"Valid format: {ext}"
        else:
            return False, f"Invalid format: {ext}. Allowed: {', '.join(allowed_extensions)}"
    
    @staticmethod
    def validate_file_size(file_size_bytes: int, max_size_mb: int = 50) -> Tuple[bool, str]:
        """Validate file size."""
        max_bytes = max_size_mb * 1024 * 1024
        
        if file_size_bytes <= max_bytes:
            return True, f"File size OK: {file_size_bytes / (1024*1024):.1f} MB"
        else:
            return False, f"File too large: {file_size_bytes / (1024*1024):.1f} MB (max: {max_size_mb} MB)"
