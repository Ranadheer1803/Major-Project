"""
Framework-Agnostic Image Preprocessing Module
AI-Based Ovarian Tumor Classification System (BEC785 Phase 1)

This module implements standalone, framework-agnostic image preprocessing.
It is deliberately decoupled from PyTorch/TensorFlow server code to ensure 
100% portability to Raspberry Pi edge hardware in Phase 2.

Input Tensor Specs:
- Image Dimensions: 224 x 224 x 3 (RGB)
- Data Type: float32
- Intensity Normalization: Standardized to [0.0, 1.0] (or ImageNet mean/std)
- Layout: NCHW format [batch, channels, height, width] for PyTorch/ONNX
          NHWC format [batch, height, width, channels] for TFLite/TensorFlow
"""

import io
import numpy as np
from PIL import Image, ImageOps, ImageEnhance


TARGET_SIZE = (224, 224)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(image_input) -> Image.Image:
    """
    Loads an image from a file path, file-like byte stream, or PIL Image.
    Handles RGB conversion and EXIF orientation corrections.
    """
    if isinstance(image_input, Image.Image):
        img = image_input
    elif isinstance(image_input, (bytes, io.BytesIO)):
        if isinstance(image_input, bytes):
            image_input = io.BytesIO(image_input)
        img = Image.open(image_input)
    elif isinstance(image_input, str):
        img = Image.open(image_input)
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    # Auto-orient using EXIF tag if present
    img = ImageOps.exif_transpose(img)
    # Ensure 3-channel RGB format (ultrasound images may be grayscale L or RGBA)
    return img.convert("RGB")


def preprocess_image(image_input, format_layout="NCHW", normalize_imagenet=True) -> np.ndarray:
    """
    Core framework-agnostic preprocessing function.
    
    Steps:
    1. Load & convert to RGB
    2. Resize to 224x224 via Bicubic interpolation
    3. Convert to float32 NumPy array in range [0, 1]
    4. Apply Optional ImageNet Mean/Std normalization
    5. Add batch dimension and format to NCHW or NHWC
    
    Args:
        image_input: path, bytes, or PIL Image
        format_layout: "NCHW" (PyTorch/ONNX) or "NHWC" (TFLite/TensorFlow)
        normalize_imagenet: if True, applies ImageNet mean & std normalization
        
    Returns:
        np.ndarray of shape (1, 3, 224, 224) or (1, 224, 224, 3)
    """
    img = load_image(image_input)
    
    # High-quality bicubic resize to target dimensions
    img_resized = img.resize(TARGET_SIZE, Image.Resampling.BICUBIC)
    
    # Convert to float32 array in range [0.0, 1.0]
    img_array = np.asarray(img_resized, dtype=np.float32) / 255.0  # Shape: (224, 224, 3)
    
    if normalize_imagenet:
        # Broadcasting across spatial dimensions
        img_array = (img_array - IMAGENET_MEAN) / IMAGENET_STD
        
    if format_layout.upper() == "NCHW":
        # Transpose from (H, W, C) -> (C, H, W)
        img_array = np.transpose(img_array, (2, 0, 1))
        # Add batch dimension -> (1, 3, 224, 224)
        tensor = np.expand_dims(img_array, axis=0)
    elif format_layout.upper() == "NHWC":
        # Add batch dimension -> (1, 224, 224, 3)
        tensor = np.expand_dims(img_array, axis=0)
    else:
        raise ValueError(f"Unknown format_layout: {format_layout}. Expected 'NCHW' or 'NHWC'.")
        
    return tensor.astype(np.float32)


def get_image_metadata(image_input) -> dict:
    """Extracts basic spatial metadata from raw input for logging & validation."""
    img = load_image(image_input)
    return {
        "original_width": img.width,
        "original_height": img.height,
        "mode": img.mode,
        "target_size": TARGET_SIZE
    }


if __name__ == "__main__":
    # Self-test preprocessing
    dummy_img = Image.new("RGB", (640, 480), color=(128, 128, 128))
    out_nchw = preprocess_image(dummy_img, format_layout="NCHW")
    out_nhwc = preprocess_image(dummy_img, format_layout="NHWC")
    print(f"Preprocessing Self-Test:")
    print(f"  NCHW tensor shape: {out_nchw.shape}, dtype: {out_nchw.dtype}")
    print(f"  NHWC tensor shape: {out_nhwc.shape}, dtype: {out_nhwc.dtype}")
