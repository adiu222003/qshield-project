"""
Q-Shield — Image Preprocessing

OpenCV pipeline that normalizes and enhances QR code images
for reliable decoding and consistent hashing.

Pipeline:
    1. Decode raw bytes → OpenCV image
    2. Normalize for consistent hashing (imencode → imdecode)
    3. Convert to grayscale
    4. Remove noise (Gaussian blur)
    5. Adaptive threshold
    6. Morphological close (fill gaps in QR modules)
    7. Sharpen
"""

from typing import Optional, Tuple

import cv2
import numpy as np

from qshield.utils import get_logger

logger = get_logger("preprocessing")


def bytes_to_image(raw: bytes) -> Optional[np.ndarray]:
    """Decode raw file bytes into an OpenCV BGR image."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        logger.error("Failed to decode image bytes")
    return img


def normalize_image(img: np.ndarray) -> np.ndarray:
    """
    Re-encode to PNG and decode back so the pixel values are
    independent of the original compression format.
    This ensures consistent hashing regardless of upload format.
    """
    success, buf = cv2.imencode(".png", img)
    if not success:
        logger.warning("imencode failed; returning original image")
        return img
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert BGR image to single-channel grayscale."""
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def remove_noise(gray: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Apply Gaussian blur to suppress high-frequency noise."""
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def adaptive_threshold(gray: np.ndarray) -> np.ndarray:
    """Binarize using adaptive Gaussian thresholding."""
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=2,
    )


def morphological_close(binary: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Close small gaps in QR modules."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def sharpen(img: np.ndarray) -> np.ndarray:
    """Apply an unsharp-mask sharpening kernel."""
    kernel = np.array([
        [ 0, -1,  0],
        [-1,  5, -1],
        [ 0, -1,  0],
    ], dtype=np.float32)
    return cv2.filter2D(img, -1, kernel)


def preprocess(raw_bytes: bytes) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Full preprocessing pipeline.

    Parameters
    ----------
    raw_bytes : bytes
        Raw uploaded image file content.

    Returns
    -------
    (original, processed) : tuple[ndarray | None, ndarray | None]
        *original*  — normalized BGR image (for hashing / OCR).
        *processed* — binarized + sharpened image (for QR decoding).
    """
    img = bytes_to_image(raw_bytes)
    if img is None:
        return None, None

    # Normalize for consistent hashing
    img = normalize_image(img)
    original = img.copy()

    gray = to_grayscale(img)
    denoised = remove_noise(gray)
    binary = adaptive_threshold(denoised)
    closed = morphological_close(binary)
    sharp = sharpen(closed)

    logger.info(
        "Preprocessed image: %dx%d → grayscale → threshold → sharpen",
        img.shape[1], img.shape[0],
    )
    return original, sharp
