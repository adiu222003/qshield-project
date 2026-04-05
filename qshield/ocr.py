"""
Q-Shield — OCR Context Detection

Extracts text from the QR code image region using Tesseract OCR,
then looks for brand names (with fuzzy matching) and urgency
keywords that may indicate a phishing lure. Compares any detected
brand with the actual URL domain to find mismatches.
"""

import os
import sys
from typing import Dict, List, Optional
from urllib.parse import urlparse

import cv2
import numpy as np

try:
    import pytesseract

    # Auto-detect Tesseract path on Windows
    if sys.platform == "win32" and not os.getenv("TESSERACT_CMD"):
        _win_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.isfile(_win_path):
            pytesseract.pytesseract.tesseract_cmd = _win_path
    elif os.getenv("TESSERACT_CMD"):
        pytesseract.pytesseract.tesseract_cmd = os.getenv("TESSERACT_CMD")
except ImportError:
    pytesseract = None

from fuzzywuzzy import fuzz

from qshield.config import (
    BRAND_LIST,
    URGENCY_KEYWORDS,
    FUZZY_MATCH_THRESHOLD,
)
from qshield.utils import get_logger

logger = get_logger("ocr")


def extract_text(image: np.ndarray) -> str:
    """
    Run Tesseract OCR on *image* and return the extracted text.
    Falls back to an empty string if Tesseract is unavailable.
    """
    if pytesseract is None:
        logger.warning("pytesseract is not installed; OCR skipped")
        return ""
    try:
        # Ensure grayscale for better OCR
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        text = pytesseract.image_to_string(gray, config="--psm 6")
        return text.strip()
    except Exception as exc:
        logger.warning("Tesseract OCR failed: %s", exc)
        return ""


def detect_brands(text: str) -> List[Dict]:
    """
    Detect brand names in *text* using fuzzy matching.
    This catches character-substitution tricks like
    "Micr0soft", "PaypaI", "Go0gle".

    Returns list of {"brand": str, "score": int}.
    """
    if not text:
        return []

    words = text.lower()
    matches = []
    for brand in BRAND_LIST:
        # Check partial ratio (handles substrings)
        score = fuzz.partial_ratio(brand, words)
        if score >= FUZZY_MATCH_THRESHOLD:
            matches.append({"brand": brand, "score": score})
    return matches


def detect_urgency(text: str) -> List[str]:
    """Return urgency keywords found in *text*."""
    if not text:
        return []
    lower = text.lower()
    return [kw for kw in URGENCY_KEYWORDS if kw in lower]


def check_brand_domain_match(brand: str, url: str) -> bool:
    """
    Return True if *brand* appears in the domain of *url*.
    A mismatch indicates potential impersonation.
    """
    try:
        domain = urlparse(url).hostname or ""
        return brand.lower().replace(" ", "") in domain.lower()
    except Exception:
        return False


def analyze_ocr(
    image: np.ndarray,
    url: str,
) -> Dict:
    """
    Full OCR analysis pipeline.

    Returns
    -------
    dict
        {
            "ocr_text":           str,
            "brands_detected":    list[dict],
            "urgency_keywords":   list[str],
            "brand_mismatch":     bool,
            "mismatched_brand":   str | None,
            "ocr_risk_score":     float (0.0–1.0),
        }
    """
    text = extract_text(image)
    brands = detect_brands(text)
    urgency = detect_urgency(text)

    risk = 0.0
    mismatch = False
    mismatched_brand = None

    # Brand mismatch check
    if brands:
        top_brand = brands[0]["brand"]
        if not check_brand_domain_match(top_brand, url):
            mismatch = True
            mismatched_brand = top_brand
            risk += 0.5
            logger.warning(
                "Brand mismatch: image says '%s' but URL domain is '%s'",
                top_brand,
                urlparse(url).hostname,
            )

    # Urgency keywords add risk
    if urgency:
        risk += min(len(urgency) * 0.1, 0.3)

    # Additional brand detections
    if len(brands) > 1:
        risk += 0.1

    risk = min(risk, 1.0)

    result = {
        "ocr_text": text,
        "brands_detected": brands,
        "urgency_keywords": urgency,
        "brand_mismatch": mismatch,
        "mismatched_brand": mismatched_brand,
        "ocr_risk_score": round(risk, 4),
    }
    logger.info(
        "OCR analysis: %d brand(s), %d urgency keyword(s), mismatch=%s, risk=%.2f",
        len(brands), len(urgency), mismatch, risk,
    )
    return result
