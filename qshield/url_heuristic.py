"""
Q-Shield — URL Heuristic Scorer

Provides a direct lexical risk score for URLs based on deterministic
rules. Unlike the ML model, this does NOT require network access
and will reliably flag suspicious URLs even when domains are unreachable.

Returns a score from 0.0 to 1.0.
"""

import re
from urllib.parse import urlparse

import tldextract

from qshield.config import BRAND_LIST, SUSPICIOUS_TLDS, FREE_HOSTING_DOMAINS, URGENCY_KEYWORDS
from qshield.utils import get_logger

logger = get_logger("url_heuristic")


def score_url_heuristic(url: str) -> float:
    """
    Score a URL based on lexical heuristic rules.

    Returns a float between 0.0 (benign) and 1.0 (highly suspicious).
    """
    if not url:
        return 0.0

    points = 0
    max_points = 10  # normalize to 0-1

    parsed = urlparse(url)
    ext = tldextract.extract(url)
    domain_full = f"{ext.domain}.{ext.suffix}".lower()
    registered_domain = (ext.domain or "").lower()
    subdomain = (ext.subdomain or "").lower()
    suffix = (ext.suffix or "").lower()
    path = (parsed.path or "").lower()
    full = url.lower()

    # 1. No HTTPS (+1)
    if parsed.scheme != "https":
        points += 1

    # 2. Suspicious TLD (+2)
    if suffix in SUSPICIOUS_TLDS:
        points += 2

    # 3. Free hosting domain (+1)
    if any(domain_full.endswith(h) for h in FREE_HOSTING_DOMAINS):
        points += 1

    # 4. Brand impersonation in domain/subdomain (+2)
    #    Only if the brand is NOT the registered domain itself
    brands_found = [b for b in BRAND_LIST if b in full and b != registered_domain]
    if brands_found:
        points += 2

    # 5. Urgency keywords in URL (+1, max once)
    if any(kw in full for kw in URGENCY_KEYWORDS):
        points += 1

    # 6. Excessive hyphens in domain (+1 if >=3)
    domain_with_sub = f"{subdomain}.{ext.domain}" if subdomain else ext.domain or ""
    if domain_with_sub.count("-") >= 3:
        points += 1

    # 7. Long URL (>100 chars → +1)
    if len(url) > 100:
        points += 1

    # 8. IP address in URL (+2)
    if re.search(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", full):
        points += 2

    score = min(points / max_points, 1.0)

    if score > 0.3:
        logger.info(
            "URL heuristic score: %.2f (points=%d) for %s",
            score, points, url[:80],
        )

    return round(score, 2)
