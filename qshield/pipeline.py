"""
Q-Shield — Pipeline Orchestrator

Wires all detection modules together in the correct execution
order and produces a unified result dictionary.

Pipeline:
    1. Image normalization + preprocessing
    2. Image hash blacklist check
    3. QR decoding
    4. Redirect resolution
    5. Cloaking detection
    6. OCR context analysis
    7. URL reputation check
    8. Lexical feature extraction
    9. ML classification
   10. Landing page analysis
   11. Risk aggregation
   12. Explanation generation
"""

from typing import Any, Dict, Optional

import numpy as np

from qshield.preprocessing import preprocess
from qshield.imghash import check_hash
from qshield.decoder import extract_url
from qshield.redirect import resolve_redirects
from qshield.cloaking import detect_cloaking
from qshield.ocr import analyze_ocr
from qshield.reputation import check_reputation
from qshield.features import extract_features, feature_names
from qshield.model import load_model, predict_url
from qshield.page_analyzer import analyze_page
from qshield.aggregator import aggregate
from qshield.url_heuristic import score_url_heuristic
from qshield.explainer import generate_explanation
from qshield.utils import get_logger

logger = get_logger("pipeline")


def run_pipeline(image_bytes: bytes) -> Dict:
    """
    Execute the full Q-Shield detection pipeline on raw image bytes.

    Returns a comprehensive result dictionary suitable for the
    API response and UI display.
    """
    result: Dict[str, Any] = {
        "url_raw": None,
        "url_final": None,
        "redirect_chain": [],
        "ocr_text": "",
        "ml_score": 0.0,
        "ml_probability": 0.0,
        "reputation_score": 0.0,
        "cloaking_result": {},
        "ocr_result": {},
        "reputation_result": {},
        "page_analysis": {},
        "scores": {},
        "total_score": 0,
        "classification": "SAFE",
        "explanation": "",
        "errors": [],
    }

    # ── 1. Preprocessing ─────────────────────────────────────
    logger.info("Step 1: Image preprocessing")
    original, processed = preprocess(image_bytes)
    if original is None or processed is None:
        result["errors"].append("Image preprocessing failed")
        result["classification"] = "SAFE"
        result["explanation"] = "Could not process the uploaded image."
        return result

    # ── 2. Image hash check ──────────────────────────────────
    logger.info("Step 2: Image hash blacklist check")
    hash_match, hash_confidence, hash_label = check_hash(image_bytes, original)

    # ── 3. QR decoding ───────────────────────────────────────
    logger.info("Step 3: QR decoding")
    url_raw = extract_url(processed)
    if not url_raw:
        # Try on original image as fallback
        url_raw = extract_url(original)
    if not url_raw:
        result["errors"].append("No QR code detected")
        if hash_match:
            # Hash matched but no URL decoded — still dangerous
            agg = aggregate(hash_match=True, hash_confidence=hash_confidence)
            result["total_score"] = agg["total_score"]
            result["classification"] = agg["classification"]
            result["explanation"] = "Known malicious QR image (hash match), URL could not be decoded."
        return result

    result["url_raw"] = url_raw

    # ── 4. Redirect resolution ───────────────────────────────
    logger.info("Step 4: Redirect resolution")
    redirect_result = resolve_redirects(url_raw)
    url_final = redirect_result["final_url"]
    result["url_final"] = url_final
    result["redirect_chain"] = redirect_result["redirect_chain"]

    # ── 5. Cloaking detection ────────────────────────────────
    logger.info("Step 5: Cloaking detection")
    try:
        cloaking_result = detect_cloaking(url_final)
    except Exception as exc:
        logger.warning("Cloaking detection failed: %s", exc)
        cloaking_result = {"cloaking_detected": False, "similarity": 1.0, "risk_score": 0.0}
    result["cloaking_result"] = cloaking_result

    # ── 6. OCR analysis ──────────────────────────────────────
    logger.info("Step 6: OCR context analysis")
    try:
        ocr_result = analyze_ocr(original, url_final)
    except Exception as exc:
        logger.warning("OCR analysis failed: %s", exc)
        ocr_result = {"ocr_text": "", "ocr_risk_score": 0.0}
    result["ocr_result"] = ocr_result
    result["ocr_text"] = ocr_result.get("ocr_text", "")

    # ── 7. Reputation check ──────────────────────────────────
    logger.info("Step 7: URL reputation check")
    try:
        reputation_result = check_reputation(url_final)
    except Exception as exc:
        logger.warning("Reputation check failed: %s", exc)
        reputation_result = {"reputation_score": 0.0}
    result["reputation_result"] = reputation_result

    # ── 8-9. Feature extraction + ML ─────────────────────────
    logger.info("Step 8-9: Feature extraction and ML classification")
    ml_probability = 0.0
    feature_vector = None
    fnames = feature_names()

    try:
        feats = extract_features(url_final, include_whois=False)
        feature_vector = np.array([feats[n] for n in fnames], dtype=np.float64)

        model = load_model()
        if model is not None and model.is_fitted:
            ml_probability, _ = predict_url(model, feature_vector)
        else:
            logger.warning("No trained model available; ML score = 0")
    except Exception as exc:
        logger.warning("ML classification failed: %s", exc)
        result["errors"].append(f"ML classification error: {exc}")

    result["ml_probability"] = round(ml_probability, 4)
    result["ml_score"] = round(ml_probability, 4)

    # ── 10. Landing page analysis ────────────────────────────
    logger.info("Step 10: Landing page analysis")
    try:
        page_result = analyze_page(url_final)
    except Exception as exc:
        logger.warning("Page analysis failed: %s", exc)
        page_result = {"page_risk_score": 0}
    result["page_analysis"] = page_result

    # ── 10. URL heuristic scoring ────────────────────────────
    logger.info("Step 10: URL heuristic scoring")
    url_heuristic_score = score_url_heuristic(url_final)
    result["url_heuristic_score"] = url_heuristic_score

    # ── 11. Risk aggregation ─────────────────────────────────
    logger.info("Step 11: Risk aggregation")
    agg = aggregate(
        ml_score=ml_probability,
        ocr_score=ocr_result.get("ocr_risk_score", 0.0),
        reputation_score=reputation_result.get("reputation_score", 0.0),
        cloaking_score=cloaking_result.get("risk_score", 0.0),
        page_score=page_result.get("page_risk_score", 0),
        url_heuristic_score=url_heuristic_score,
        hash_match=hash_match,
        hash_confidence=hash_confidence,
        url=url_final,
    )
    result["scores"] = agg["scores"]
    result["total_score"] = agg["total_score"]
    result["classification"] = agg["classification"]
    result["reputation_score"] = reputation_result.get("reputation_score", 0.0)

    # ── 12. Explanation ──────────────────────────────────────
    logger.info("Step 12: Generating explanation")
    model_obj = load_model()
    explanation = generate_explanation(
        agg,
        ocr_result=ocr_result,
        redirect_result=redirect_result,
        cloaking_result=cloaking_result,
        page_result=page_result,
        reputation_result=reputation_result,
        ml_probability=ml_probability,
        model=model_obj,
        feature_vector=feature_vector,
        feature_names=fnames if feature_vector is not None else None,
    )
    result["explanation"] = explanation

    logger.info(
        "Pipeline complete: %s → score %d → %s",
        url_raw[:60], result["total_score"], result["classification"],
    )
    return result
