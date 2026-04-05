"""
Q-Shield — Explanation Engine

Generates human-readable, structured explanations of the risk
assessment. Optionally includes SHAP-based ML feature importance.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from qshield.utils import get_logger

logger = get_logger("explainer")


def _shap_explanation(
    model: Any,
    feature_vector: np.ndarray,
    feature_names: List[str],
    top_n: int = 5,
) -> List[str]:
    """
    Show top contributing features. Tries SHAP first, falls back
    to Random Forest feature importances if SHAP fails.
    """
    # ── Attempt 1: SHAP TreeExplainer ────────────────────────
    try:
        import shap
        explainer = shap.TreeExplainer(model.rf)
        X = feature_vector.reshape(1, -1)
        sv = explainer.shap_values(X)
        # For binary classification, use class-1 SHAP values
        if isinstance(sv, list):
            values = np.array(sv[1][0], dtype=np.float64)
        elif sv.ndim == 3:
            values = np.array(sv[0, :, 1], dtype=np.float64)
        else:
            values = np.array(sv[0], dtype=np.float64)
        # Top features by absolute SHAP value
        indices = np.argsort(np.abs(values))[::-1][:top_n]
        lines = []
        for i in indices:
            direction = "↑ increases" if float(values[i]) > 0 else "↓ decreases"
            lines.append(
                f"  • {feature_names[i]}: SHAP={float(values[i]):+.3f} ({direction} risk)"
            )
        return lines
    except Exception as exc:
        logger.debug("SHAP failed (%s), using RF importances", exc)

    # ── Fallback: Random Forest feature importances ──────────
    try:
        importances = model.rf.feature_importances_
        feat_values = feature_vector.flatten()
        indices = np.argsort(importances)[::-1][:top_n]
        lines = []
        for i in indices:
            lines.append(
                f"  • {feature_names[i]}: importance={importances[i]:.3f}, value={feat_values[i]:.2f}"
            )
        return lines
    except Exception as exc:
        logger.warning("Feature importance fallback also failed: %s", exc)
        return ["  • Feature analysis unavailable"]


def generate_explanation(
    aggregation: Dict,
    *,
    ocr_result: Optional[Dict] = None,
    redirect_result: Optional[Dict] = None,
    cloaking_result: Optional[Dict] = None,
    page_result: Optional[Dict] = None,
    reputation_result: Optional[Dict] = None,
    ml_probability: float = 0.0,
    model: Any = None,
    feature_vector: Optional[np.ndarray] = None,
    feature_names: Optional[List[str]] = None,
) -> str:
    """
    Build a comprehensive human-readable explanation.

    Returns a multi-line formatted string.
    """
    classification = aggregation["classification"]
    total = aggregation["total_score"]
    reasons = aggregation.get("reasons", [])

    lines = [
        f"{'=' * 50}",
        f"  Q-SHIELD VERDICT: {classification}",
        f"  Risk Score: {total}/100",
        f"{'=' * 50}",
        "",
        "Reasons:",
    ]
    for r in reasons:
        lines.append(f"  • {r}")

    # ── Detailed breakdown ───────────────────────────────────
    lines.append("")
    lines.append("Detailed Breakdown:")

    # ML
    lines.append(f"\n  [ML Classification]")
    lines.append(f"    Probability of malicious: {ml_probability:.2%}")
    if model and feature_vector is not None and feature_names:
        lines.append("    Top contributing features:")
        lines.extend(_shap_explanation(model, feature_vector, feature_names))

    # OCR
    if ocr_result:
        lines.append(f"\n  [OCR Context Analysis]")
        lines.append(f"    Text extracted: {bool(ocr_result.get('ocr_text'))}")
        if ocr_result.get("brands_detected"):
            brands = ", ".join(b["brand"] for b in ocr_result["brands_detected"])
            lines.append(f"    Brands detected: {brands}")
        if ocr_result.get("brand_mismatch"):
            lines.append(
                f"    ⚠ Brand mismatch: '{ocr_result['mismatched_brand']}' "
                f"detected in image but not in URL domain"
            )
        if ocr_result.get("urgency_keywords"):
            lines.append(
                f"    Urgency keywords: {', '.join(ocr_result['urgency_keywords'])}"
            )

    # Redirect
    if redirect_result:
        lines.append(f"\n  [Redirect Chain]")
        chain = redirect_result.get("redirect_chain", [])
        lines.append(f"    Hops: {redirect_result.get('hop_count', 0)}")
        if redirect_result.get("is_shortened"):
            lines.append("    ⚠ URL shortener detected in chain")
        for i, hop in enumerate(chain):
            lines.append(f"    {i+1}. {hop}")

    # Cloaking
    if cloaking_result:
        lines.append(f"\n  [Cloaking Detection]")
        lines.append(
            f"    Desktop/Mobile similarity: "
            f"{cloaking_result.get('similarity', 1.0):.2%}"
        )
        if cloaking_result.get("cloaking_detected"):
            lines.append("    ⚠ Content cloaking detected")

    # Reputation
    if reputation_result:
        lines.append(f"\n  [URL Reputation]")
        rep_score = reputation_result.get("reputation_score", 0.0)
        lines.append(f"    Reputation score: {rep_score:.2f}")

        # Blacklist
        if reputation_result.get("blacklisted"):
            lines.append("    ⚠ Domain found in local blacklist")
        else:
            lines.append("    Local blacklist: Not listed")

        # VirusTotal
        vt = reputation_result.get("virustotal", {})
        if vt.get("error"):
            lines.append(f"    VirusTotal: {vt['error']}")
        elif vt.get("flagged"):
            lines.append(
                f"    ⚠ VirusTotal: {vt['positives']}/{vt['total']} engines flagged"
            )
        else:
            lines.append(f"    VirusTotal: Clean ({vt.get('total', 0)} engines scanned)")

        # Google Safe Browsing
        gs = reputation_result.get("google_safe", {})
        if gs.get("error"):
            lines.append(f"    Google Safe Browsing: {gs['error']}")
        elif gs.get("flagged"):
            lines.append(f"    ⚠ Google Safe Browsing: {gs['threats']}")
        else:
            lines.append("    Google Safe Browsing: Clean")

        # ANY.RUN
        ar = reputation_result.get("anyrun", {})
        if ar.get("error"):
            lines.append(f"    ANY.RUN: {ar['error']}")
        elif ar.get("flagged"):
            verdict = ar.get("verdict", "malicious").upper()
            threats = ar.get("threats", [])
            threat_str = f" ({', '.join(threats)})" if threats else ""
            lines.append(f"    ⚠ ANY.RUN: {verdict}{threat_str}")
        else:
            lines.append("    ANY.RUN: Clean / Not found")

    # Page Analysis
    if page_result and not page_result.get("error"):
        lines.append(f"\n  [Landing Page Analysis]")
        if page_result.get("login_form_detected"):
            lines.append("    ⚠ Login/credential form detected")
        if page_result.get("brand_detected"):
            lines.append(f"    Brand on page: {page_result['brand_detected']}")
            if not page_result.get("domain_match"):
                lines.append("    ⚠ Brand does NOT match URL domain")
        if page_result.get("suspicious_scripts"):
            lines.append("    ⚠ Suspicious JavaScript patterns found")
        if page_result.get("external_resources"):
            lines.append("    ⚠ Multiple external resource domains loaded")
        lines.append(
            f"    Page risk score: {page_result.get('page_risk_score', 0)}/30"
        )

    # Score breakdown
    scores = aggregation.get("scores", {})
    lines.append(f"\n  [Score Breakdown]")
    for module, score in scores.items():
        lines.append(f"    {module:>12s}: {score:.1f}")
    lines.append(f"    {'TOTAL':>12s}: {total}/100")

    explanation = "\n".join(lines)
    logger.info("Generated explanation (%d lines)", len(lines))
    return explanation
