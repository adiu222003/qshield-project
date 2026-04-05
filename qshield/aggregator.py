"""
Q-Shield — Risk Aggregator

Combines module scores into a final 0-100 risk score.

Weight Strategy:

    ML            → 35
    OCR           → 15
    Reputation    → 20
    Cloaking      → 5
    Page Analysis → 25
    ---------------------
    Total         = 100

Classification:

    0-35   → SAFE
    36-65  → WARNING
    66-100 → DANGEROUS

Whitelist:

    Trusted domains (google.com, github.com, etc.) have their
    ML contribution capped at 50% and the ML override is disabled,
    preventing false positives on well-known benign sites.
"""

from typing import Dict, Optional
from urllib.parse import urlparse

import tldextract

from qshield.config import RISK_WEIGHTS, THRESHOLD_SAFE, THRESHOLD_WARNING, TRUSTED_DOMAINS
from qshield.utils import get_logger

logger = get_logger("aggregator")


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp values safely into range."""
    return max(low, min(value, high))


def _is_trusted(url: str) -> bool:
    """Check if the URL belongs to a trusted domain."""
    if not url:
        return False
    try:
        ext = tldextract.extract(url)
        registered = f"{ext.domain}.{ext.suffix}".lower()
        return registered in TRUSTED_DOMAINS
    except Exception:
        return False


def aggregate(
    *,
    ml_score: float = 0.0,
    ocr_score: float = 0.0,
    reputation_score: float = 0.0,
    cloaking_score: float = 0.0,
    page_score: float = 0.0,
    url_heuristic_score: float = 0.0,
    hash_match: bool = False,
    hash_confidence: float = 0.0,
    url: Optional[str] = None,
) -> Dict:
    """
    Aggregate scores from all detection modules.

    Returns:
        {
            scores: {module: weighted_score}
            total_score: int
            classification: SAFE/WARNING/DANGEROUS
            reasons: list[str]
        }
    """

    w = RISK_WEIGHTS

    # Clamp incoming values
    ml_score = _clamp(ml_score)
    ocr_score = _clamp(ocr_score)
    reputation_score = _clamp(reputation_score)
    url_heuristic_score = _clamp(url_heuristic_score)

    # Check whitelist
    trusted = _is_trusted(url) if url else False

    # Weighted scores
    # If trusted, cap ML contribution at 50% and zero out heuristic
    ml_weight_effective = w["ml"] * 0.5 if trusted else w["ml"]
    heuristic_weight_effective = 0 if trusted else w["url_heuristic"]

    scores = {
        "ml": round(ml_score * ml_weight_effective, 2),
        "url_heuristic": round(url_heuristic_score * heuristic_weight_effective, 2),
        "ocr": round(ocr_score * w["ocr"], 2),
        "reputation": round(reputation_score * w["reputation"], 2),
    }

    total = sum(scores.values())
    total = min(round(total), 100)

    # ML Override — only if NOT trusted AND corroborating signals exist
    ml_override_triggered = False
    if not trusted and ml_score >= 0.90 and (
        url_heuristic_score > 0.3
        or reputation_score > 0
        or ocr_score > 0
    ):
        total = max(total, 70)
        ml_override_triggered = True
        logger.info(
            "ML override triggered (ml_score=%.3f) with supporting signals",
            ml_score,
        )

    # Image hash override (always applies, even for trusted domains)
    if hash_match:
        total = max(total, 75)

    # Classify
    if total <= THRESHOLD_SAFE:
        classification = "SAFE"
    elif total <= THRESHOLD_WARNING:
        classification = "WARNING"
    else:
        classification = "DANGEROUS"

    # Build reason list
    reasons = []
    if hash_match:
        reasons.append(
            f"Image matches known malicious QR code (confidence {hash_confidence:.0%})"
        )
    if trusted:
        reasons.append("URL belongs to a trusted domain")
    if ml_override_triggered:
        reasons.append("High ML confidence indicates phishing")
    elif ml_score >= 0.5 and not trusted:
        reasons.append(f"ML classifier flagged URL (probability {ml_score:.2f})")
    if url_heuristic_score >= 0.3:
        reasons.append("URL contains suspicious lexical patterns")
    if ocr_score >= 0.3:
        reasons.append("OCR detected brand mismatch or urgency keywords")
    if reputation_score >= 0.3:
        reasons.append("URL flagged by reputation services")

    if not reasons:
        reasons.append("No significant phishing indicators detected")

    result = {
        "scores": scores,
        "total_score": total,
        "classification": classification,
        "reasons": reasons,
    }

    logger.info(
        "Risk score %d/100 → %s | ML %.2f | Heuristic %.2f | OCR %.2f | Rep %.2f | Trusted %s",
        total,
        classification,
        ml_score,
        url_heuristic_score,
        ocr_score,
        reputation_score,
        trusted,
    )

    return result