"""
Image Preprocessing Pipeline for Medical Image Analysis
========================================================

An AI-Powered Clinical Decision Support System

This module implements the preprocessing methodology as described in:
"Medical Image Analysis and Diagnosis – An AI-Powered Clinical Decision Support System"

Preprocessing Techniques (As per PDF):
1. Gaussian Filtering - Noise reduction
2. Histogram Equalization - Contrast enhancement
3. Normalization - Pixel value standardization
4. Resizing - Standard input dimensions for CNNs

Supports: X-rays, CT scans, MRI scans, Retinal fundus images, Histopathology images
"""

import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional, Union, List, Dict
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Optional: For DICOM files
try:
    import pydicom
    DICOM_AVAILABLE = True
except ImportError:
    DICOM_AVAILABLE = False


class MedicalImagePreprocessor:
    """
    A comprehensive image preprocessing class for medical images.
    
    Implements preprocessing pipeline as per research methodology:
    1. Gaussian Filtering - For noise reduction
    2. Histogram Equalization / CLAHE - For contrast enhancement
    3. Normalization - Pixel values to [0, 1]
    4. Resizing - To standard CNN input dimensions (224x224)
    
    Supported Medical Image Modalities:
    - X-Ray: Chest radiographs, bone X-rays
    - CT Scan: Computed tomography images
    - MRI: Magnetic resonance images
    - Retinal Fundus: Eye fundus photographs
    - Histopathology: Microscopic tissue images
    
    Example:
        >>> preprocessor = MedicalImagePreprocessor(target_size=(224, 224))
        >>> processed_image = preprocessor.preprocess("chest_xray.jpg")
        >>> # For batch processing
        >>> batch = preprocessor.preprocess_batch(["img1.jpg", "img2.jpg"])
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        normalize: bool = True,
        color_mode: str = "rgb",
        apply_gaussian_filter: bool = True,
        apply_histogram_eq: bool = True,
        apply_clahe: bool = True,
        gaussian_kernel_size: Tuple[int, int] = (5, 5),
        clahe_clip_limit: float = 2.0,
        clahe_tile_size: Tuple[int, int] = (8, 8)
    ):
        """
        Initialize the Medical Image Preprocessor.
        
        Args:
            target_size: Output image dimensions (width, height). Default: (224, 224)
            normalize: Whether to normalize pixel values to [0, 1]. Default: True
            color_mode: 'rgb' or 'grayscale'. Default: 'rgb'
            apply_gaussian_filter: Apply Gaussian filtering for noise reduction. Default: True
            apply_histogram_eq: Apply histogram equalization. Default: True
            apply_clahe: Apply CLAHE (Adaptive Histogram Equalization). Default: True
            gaussian_kernel_size: Kernel size for Gaussian filter. Default: (5, 5)
            clahe_clip_limit: Clip limit for CLAHE. Default: 2.0
            clahe_tile_size: Tile grid size for CLAHE. Default: (8, 8)
        """
        self.target_size = target_size
        self.normalize = normalize
        self.color_mode = color_mode
        self.apply_gaussian_filter = apply_gaussian_filter
        self.apply_histogram_eq = apply_histogram_eq
        self.apply_clahe = apply_clahe
        self.gaussian_kernel_size = gaussian_kernel_size
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_size = clahe_tile_size
        
        logger.info(f"Preprocessor initialized: target_size={target_size}, color_mode={color_mode}")
        
    def load_image(self, image_path: str) -> np.ndarray:
        """
        Load an image from file path. Supports common formats and DICOM.
        
        Supported formats:
        - JPEG, PNG, BMP, TIFF (standard formats)
        - DICOM (.dcm) - Medical imaging standard
        
        Args:
            image_path: Path to the image file
            
        Returns:
            numpy array of the image in RGB format
            
        Raises:
            ValueError: If image cannot be loaded
            FileNotFoundError: If file doesn't exist
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
            
        # Check file extension
        ext = os.path.splitext(image_path)[1].lower()
        
        if ext == '.dcm' and DICOM_AVAILABLE:
            # Load DICOM file (Medical imaging standard)
            dicom = pydicom.dcmread(image_path)
            image = dicom.pixel_array.astype(np.float32)
            # Normalize DICOM to 8-bit range
            image = ((image - image.min()) / (image.max() - image.min() + 1e-8) * 255).astype(np.uint8)
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            logger.info(f"Loaded DICOM image: {image_path}")
        else:
            # Load standard image formats
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            logger.info(f"Loaded image: {image_path}, shape: {image.shape}")
             
        return image
    
    def gaussian_filtering(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian filtering for noise reduction.
        
        As per PDF Methodology:
        Gaussian filtering smooths the image by averaging pixel values
        using a Gaussian kernel, effectively reducing random noise while
        preserving image structure.
        
        Mathematical basis:
        G(x,y) = (1/(2πσ²)) * exp(-(x²+y²)/(2σ²))
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Denoised image after Gaussian filtering
        """
        filtered = cv2.GaussianBlur(image, self.gaussian_kernel_size, 0)
        return filtered
    
    def histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """
        Apply histogram equalization for contrast enhancement.
        
        As per PDF Methodology:
        Histogram equalization redistributes pixel intensities to span
        the entire available range, improving contrast especially in
        regions with limited intensity variation.
        
        Benefits for medical imaging:
        - Enhances visibility of subtle features
        - Improves detection of abnormalities
        - Standardizes images from different sources
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Contrast-enhanced image
        """
        if len(image.shape) == 3:
            # For color images, convert to YUV and equalize Y channel
            yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            enhanced = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
        else:
            enhanced = cv2.equalizeHist(image)
            
        return enhanced
    
    def apply_clahe_enhancement(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).
        
        CLAHE is preferred over standard histogram equalization for
        medical images because:
        1. Prevents over-amplification of noise
        2. Works locally on tiles (adaptive)
        3. Clip limit prevents excessive contrast enhancement
        
        Parameters:
        - clipLimit: Threshold for contrast limiting (default: 2.0)
        - tileGridSize: Size of grid for histogram equalization (default: 8x8)
        
        Args:
            image: Input image as numpy array
            
        Returns:
            CLAHE-enhanced image
        """
        if len(image.shape) == 3:
            # Convert to LAB color space for better results
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            
            # Apply CLAHE to L-channel only
            clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit, 
                tileGridSize=self.clahe_tile_size
            )
            l_enhanced = clahe.apply(l_channel)
            
            # Merge channels back
            enhanced_lab = cv2.merge([l_enhanced, a_channel, b_channel])
            enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
        else:
            clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit, 
                tileGridSize=self.clahe_tile_size
            )
            enhanced = clahe.apply(image)
            
        return enhanced
    
    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image to target dimensions.
        
        Uses INTER_AREA for shrinking (best quality) and
        INTER_LINEAR for enlarging (good balance of speed/quality)
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Resized image
        """
        h, w = image.shape[:2]
        target_w, target_h = self.target_size
        
        if h > target_h or w > target_w:
            interpolation = cv2.INTER_AREA  # Best for shrinking
        else:
            interpolation = cv2.INTER_LINEAR  # Good for enlarging
            
        resized = cv2.resize(image, self.target_size, interpolation=interpolation)
        return resized
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize pixel values to range [0, 1].
        
        Normalization is essential for:
        - Faster model convergence during training
        - Consistent input scale across different images
        - Better gradient flow in neural networks
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Normalized image with values in [0, 1]
        """
        return image.astype(np.float32) / 255.0
    
    def convert_color_mode(self, image: np.ndarray) -> np.ndarray:
        """
        Convert image to specified color mode (RGB or Grayscale).
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Image in target color mode
        """
        if self.color_mode == "grayscale":
            if len(image.shape) == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                image = np.expand_dims(image, axis=-1)  # Add channel dimension
        elif self.color_mode == "rgb":
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                
        return image
    
    def preprocess(
        self,
        image: Union[str, np.ndarray],
        return_original: bool = False,
        return_steps: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray], Dict[str, np.ndarray]]:
        """
        Apply complete preprocessing pipeline to a medical image.
        
        As per PDF Methodology - Preprocessing Pipeline:
        ================================================
        1. Load image (if path provided)
        2. Gaussian Filtering - Noise reduction
        3. Histogram Equalization / CLAHE - Contrast enhancement
        4. Resize to target dimensions (224x224)
        5. Convert color mode (RGB/Grayscale)
        6. Normalize pixel values to [0, 1]
        
        Args:
            image: Image path (str) or numpy array
            return_original: If True, also return the original image
            return_steps: If True, return dict with all intermediate steps
            
        Returns:
            Preprocessed image (and optionally original or all steps)
        """
        steps = {}
        
        # Step 1: Load image if path is provided
        if isinstance(image, str):
            original = self.load_image(image)
        else:
            original = image.copy()
        
        steps['original'] = original.copy()
        processed = original.copy()
        
        # Step 2: Gaussian Filtering (Noise Reduction)
        if self.apply_gaussian_filter:
            processed = self.gaussian_filtering(processed)
            steps['gaussian_filtered'] = processed.copy()
        
        # Step 3: Contrast Enhancement (Histogram Equalization / CLAHE)
        if self.apply_histogram_eq:
            processed = self.histogram_equalization(processed)
            steps['histogram_equalized'] = processed.copy()
            
        if self.apply_clahe:
            processed = self.apply_clahe_enhancement(processed)
            steps['clahe_enhanced'] = processed.copy()
        
        # Step 4: Resize to target dimensions
        processed = self.resize_image(processed)
        steps['resized'] = processed.copy()
        
        # Step 5: Convert color mode
        processed = self.convert_color_mode(processed)
        steps['color_converted'] = processed.copy()
        
        # Step 6: Normalize to [0, 1]
        if self.normalize:
            processed = self.normalize_image(processed)
            steps['normalized'] = processed.copy()
        
        steps['final'] = processed
        
        if return_steps:
            return steps
        if return_original:
            return processed, original
        return processed
    
    def preprocess_batch(
        self,
        image_paths: List[str],
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Preprocess a batch of medical images.
        
        Args:
            image_paths: List of image file paths
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of preprocessed images (N, H, W, C)
        """
        try:
            from tqdm import tqdm
            iterator = tqdm(image_paths, desc="Preprocessing images") if show_progress else image_paths
        except ImportError:
            iterator = image_paths
            
        processed_images = []
        failed_images = []
        
        for path in iterator:
            try:
                processed = self.preprocess(path)
                processed_images.append(processed)
            except Exception as e:
                logger.warning(f"Error processing {path}: {e}")
                failed_images.append(path)
                continue
        
        if failed_images:
            logger.warning(f"Failed to process {len(failed_images)} images")
                
        return np.array(processed_images)
    
    def get_preprocessing_summary(self) -> Dict:
        """
        Get summary of preprocessing configuration.
        
        Returns:
            Dictionary with preprocessing settings
        """
        return {
            "target_size": self.target_size,
            "color_mode": self.color_mode,
            "gaussian_filtering": self.apply_gaussian_filter,
            "histogram_equalization": self.apply_histogram_eq,
            "clahe": self.apply_clahe,
            "normalization": self.normalize,
            "gaussian_kernel": self.gaussian_kernel_size,
            "clahe_clip_limit": self.clahe_clip_limit,
            "clahe_tile_size": self.clahe_tile_size
        }


def visualize_preprocessing_pipeline(image_path: str, save_path: Optional[str] = None):
    """
    Visualize each step of the preprocessing pipeline.
    
    Creates a comprehensive visualization showing:
    - Original image
    - After Gaussian filtering
    - After histogram equalization
    - After CLAHE
    - Final preprocessed image
    
    Useful for:
    - Understanding preprocessing effects
    - Debugging image quality issues
    - Academic presentations and reports
    
    Args:
        image_path: Path to input medical image
        save_path: Optional path to save the visualization
    """
    import matplotlib.pyplot as plt
    
    # Create preprocessor
    preprocessor = MedicalImagePreprocessor(
        target_size=(224, 224),
        normalize=False  # Keep original scale for visualization
    )
    
    # Load original image
    original = preprocessor.load_image(image_path)
    
    # Apply each step
    denoised = preprocessor.remove_noise(original.copy())
    enhanced = preprocessor.enhance_contrast(denoised.copy())
    resized = preprocessor.resize_image(enhanced.copy())
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    axes[0, 0].imshow(original)
    axes[0, 0].set_title("1. Original Image", fontsize=14)
    axes[0, 0].axis("off")
    
    axes[0, 1].imshow(denoised)
    axes[0, 1].set_title("2. After Noise Removal", fontsize=14)
    axes[0, 1].axis("off")
    
    axes[1, 0].imshow(enhanced)
    axes[1, 0].set_title("3. After Contrast Enhancement", fontsize=14)
    axes[1, 0].axis("off")
    
    axes[1, 1].imshow(resized)
    axes[1, 1].set_title("4. After Resizing (224x224)", fontsize=14)
    axes[1, 1].axis("off")
    
    plt.suptitle("Medical Image Preprocessing Pipeline", fontsize=16, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Visualization saved to: {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Example usage
    print("Medical Image Preprocessor")
    print("=" * 50)
    
    # Create preprocessor instance
    preprocessor = MedicalImagePreprocessor(
        target_size=(224, 224),
        normalize=True,
        color_mode="rgb",
        apply_noise_removal=True,
        apply_contrast_enhancement=True,
        noise_removal_method="bilateral",
        contrast_method="clahe"
    )
    
    print("\nPreprocessor Configuration:")
    print(f"  - Target Size: {preprocessor.target_size}")
    print(f"  - Color Mode: {preprocessor.color_mode}")
    print(f"  - Normalize: {preprocessor.normalize}")
    print(f"  - Noise Removal: {preprocessor.noise_removal_method}")
    print(f"  - Contrast Enhancement: {preprocessor.contrast_method}")
    
    print("\nTo use the preprocessor:")
    print('  processed_image = preprocessor.preprocess("path/to/image.jpg")')
