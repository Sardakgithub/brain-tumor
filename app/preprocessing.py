"""
preprocessing.py
----------------
Image loading, resizing, normalization, and enhancement utilities.
"""

import numpy as np
import cv2
from PIL import Image
import io


def load_image(uploaded_file) -> Image.Image:
    """
    Load image from Streamlit uploaded file object.
    
    Args:
        uploaded_file: Streamlit UploadedFile object
    
    Returns:
        PIL Image in RGB mode
    """
    if isinstance(uploaded_file, bytes):
        img = Image.open(io.BytesIO(uploaded_file))
    else:
        img = Image.open(uploaded_file)
    
    return img.convert("RGB")


def get_display_image(pil_img: Image.Image, size=(1250, 1250)) -> np.ndarray:
    """
    Convert PIL image to uint8 numpy array for display.
    
    Args:
        pil_img: PIL Image in RGB mode
        size: Target size (H, W)
    
    Returns:
        uint8 numpy array (H, W, 3)
    """
    pil_resized = pil_img.resize(size, resample=Image.BILINEAR)
    return np.asarray(pil_resized, dtype=np.uint8)


def to_model_input(pil_img: Image.Image, size=(1250, 1250)) -> np.ndarray:
    """
    Convert PIL image to model input format: float32 (1, H, W, 3) in [0, 1].
    
    Args:
        pil_img: PIL Image in RGB mode
        size: Target size (H, W)
    
    Returns:
        float32 numpy array (1, H, W, 3) with values in [0, 1]
    """
    pil_resized = pil_img.resize(size, resample=Image.BILINEAR)
    arr = np.asarray(pil_resized, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def apply_clahe(pil_img: Image.Image, clip_limit=2.0, tile_grid_size=(8, 8)) -> Image.Image:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) to image.
    
    Args:
        pil_img: PIL Image in RGB mode
        clip_limit: Contrast limit for CLAHE
        tile_grid_size: Grid size for CLAHE
    
    Returns:
        PIL Image with CLAHE applied
    """
    # Convert to numpy
    img_np = np.asarray(pil_img, dtype=np.uint8)
    
    # Convert RGB to LAB (only enhance L channel for better results)
    img_lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    l_channel = img_lab[:, :, 0]
    
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)
    
    # Combine back
    img_lab[:, :, 0] = l_enhanced
    img_enhanced = cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)
    
    return Image.fromarray(img_enhanced, mode='RGB')


def normalize_image(img: np.ndarray, mean=None, std=None) -> np.ndarray:
    """
    Normalize image using mean and std.
    
    Args:
        img: Image array
        mean: Per-channel mean (optional)
        std: Per-channel std (optional)
    
    Returns:
        Normalized image
    """
    if mean is None or std is None:
        # Use ImageNet defaults
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
    
    img = (img - mean) / (std + 1e-8)
    return img
