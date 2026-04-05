"""
Q-Shield — QR Code Decoder

Uses pyzbar to detect QR regions, decode payloads, and
validate that the result is a usable URL.
"""

from typing import List, Optional

import cv2
import numpy as np
from pyzbar.pyzbar import decode, ZBarSymbol

from qshield.utils import get_logger, is_valid_url, normalize_url

logger = get_logger("decoder")


def decode_qr(image: np.ndarray) -> List[str]:
    """
    Detect and decode all QR codes in *image*.

    Parameters
    ----------
    image : np.ndarray
        Grayscale or BGR image (preprocessed preferred).

    Returns
    -------
    list[str]
        Decoded data strings (may be empty).
    """
    results = decode(image, symbols=[ZBarSymbol.QRCODE])
    payloads = []
    for obj in results:
        try:
            data = obj.data.decode("utf-8", errors="replace")
            payloads.append(data)
            logger.info("Decoded QR payload: %s", data[:120])
        except Exception as exc:
            logger.warning("Failed to decode QR object: %s", exc)
    return payloads


def extract_url(image: np.ndarray) -> Optional[str]:
    """
    Convenience wrapper: decode QR codes from *image* and return
    the first payload that looks like a valid URL.

    Falls back to trying both the original image and a re-thresholded
    version to maximise decode success rate.
    """
    # Try original image first
    payloads = decode_qr(image)

    # If no result, try with Otsu thresholding as fallback
    if not payloads:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        payloads = decode_qr(otsu)

    # Return first valid URL
    for payload in payloads:
        url = normalize_url(payload.strip())
        if is_valid_url(url):
            logger.info("Extracted URL: %s", url)
            return url
        else:
            logger.warning("Payload is not a valid URL: %s", payload[:120])

    if payloads:
        # Return raw payload even if not a perfect URL
        return payloads[0].strip()

    logger.warning("No QR code detected in image")
    return None
