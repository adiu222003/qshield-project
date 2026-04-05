"""
Q-Shield — Cloaking Detection

Detects server-side cloaking by comparing the visible text served
to a desktop browser versus a mobile browser.

Technique:
    1. Fetch page with desktop User-Agent
    2. Fetch page with mobile User-Agent
    3. Strip <script> and <style> tags to isolate visible text
    4. Vectorize with TF-IDF
    5. Compute cosine similarity
    6. If similarity < threshold → flag cloaking risk
"""

import re
from typing import Dict, Optional

from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from qshield.config import (
    API_TIMEOUT,
    CLOAKING_SIMILARITY_THRESHOLD,
    USER_AGENT_DESKTOP,
    USER_AGENT_MOBILE,
    MAX_PAGE_SIZE,
)
from qshield.utils import get_logger, safe_get

logger = get_logger("cloaking")


def _extract_visible_text(html: str) -> str:
    """
    Remove <script>, <style>, and HTML tags, returning only the
    visible text content. This makes the TF-IDF comparison
    less noisy (reviewer feedback incorporated).
    """
    soup = BeautifulSoup(html, "html.parser")
    # Remove script and style elements
    for tag in soup(["script", "style", "noscript", "meta", "link"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    # Collapse whitespace
    return re.sub(r"\s+", " ", text).strip()


def detect_cloaking(url: str) -> Dict:
    """
    Compare page content served to desktop vs. mobile user agents.

    Returns
    -------
    dict
        {
            "cloaking_detected": bool,
            "similarity":        float (0.0–1.0),
            "risk_score":        float (0.0–1.0),
            "error":             str | None,
        }
    """
    result = {
        "cloaking_detected": False,
        "similarity": 1.0,
        "risk_score": 0.0,
        "error": None,
    }

    # Fetch with desktop UA
    resp_desktop = safe_get(
        url,
        headers={"User-Agent": USER_AGENT_DESKTOP},
        allow_redirects=True,
        max_size=MAX_PAGE_SIZE,
    )
    if resp_desktop is None:
        result["error"] = "Desktop request failed"
        return result

    # Fetch with mobile UA
    resp_mobile = safe_get(
        url,
        headers={"User-Agent": USER_AGENT_MOBILE},
        allow_redirects=True,
        max_size=MAX_PAGE_SIZE,
    )
    if resp_mobile is None:
        result["error"] = "Mobile request failed"
        return result

    text_desktop = _extract_visible_text(resp_desktop.text)
    text_mobile = _extract_visible_text(resp_mobile.text)

    if not text_desktop or not text_mobile:
        # Can't compare empty pages
        return result

    try:
        vectorizer = TfidfVectorizer()
        tfidf = vectorizer.fit_transform([text_desktop, text_mobile])
        sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    except ValueError:
        # e.g. empty vocabulary
        return result

    result["similarity"] = round(float(sim), 4)

    if sim < CLOAKING_SIMILARITY_THRESHOLD:
        result["cloaking_detected"] = True
        # Scale risk: lower similarity → higher risk
        result["risk_score"] = round(1.0 - sim, 4)
        logger.warning(
            "Cloaking detected for %s (similarity=%.3f)", url, sim,
        )
    else:
        logger.info("No cloaking detected (similarity=%.3f)", sim)

    return result
