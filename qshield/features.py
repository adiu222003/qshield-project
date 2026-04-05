"""
Q-Shield — URL Lexical Feature Extraction

Extracts ~30 engineered features from URLs for the ML classifier.

Focus areas:
• URL structure
• entropy / randomness
• suspicious hosting
• typosquatting indicators
• brand impersonation
• domain metadata
"""

import math
import re
import string
from collections import Counter
from typing import Dict, List
from urllib.parse import urlparse, parse_qs

import tldextract

from qshield.config import (
    BRAND_LIST,
    FREE_HOSTING_DOMAINS,
    SUSPICIOUS_TLDS,
)
from qshield.utils import get_logger, contains_ip_address

logger = get_logger("features")


# safer keyword list (reduced false positives)
_SUSPICIOUS_KEYWORDS = [
    "verify",
    "update",
    "secure",
    "confirm",
    "suspend",
    "alert",
    "credential",
    "wallet",
    "recover",
]


# --------------------------------------------------
# entropy
# --------------------------------------------------

def _entropy(text: str) -> float:
    if not text:
        return 0.0

    counts = Counter(text)
    length = len(text)

    return -sum(
        (freq / length) * math.log2(freq / length)
        for freq in counts.values()
    )


# --------------------------------------------------
# helper functions
# --------------------------------------------------

def _count(text: str, char: str) -> int:
    return text.count(char)


def _has_port(url: str) -> bool:
    parsed = urlparse(url)

    try:
        if parsed.port and parsed.port not in (80, 443):
            return True
    except Exception:
        pass

    return bool(re.search(r":\d{2,5}(?:/|$)", url))


def _domain_age_days(domain: str) -> int:
    """
    Optional WHOIS lookup (slow)
    """
    try:
        import whois
        from datetime import datetime

        w = whois.whois(domain)

        creation = w.creation_date

        if isinstance(creation, list):
            creation = creation[0]

        if creation:
            return max((datetime.utcnow() - creation).days, 0)

    except Exception:
        pass

    return -1


# --------------------------------------------------
# feature extractor
# --------------------------------------------------

def extract_features(url: str, *, include_whois: bool = False) -> Dict[str, float]:

    parsed = urlparse(url)

    ext = tldextract.extract(url)

    domain = ext.top_domain_under_public_suffix or ""
    subdomain = ext.subdomain or ""
    suffix = ext.suffix or ""

    path = parsed.path or ""
    query = parsed.query or ""

    full = url.lower()

    features: Dict[str, float] = {}

    # --------------------------------------------------
    # length features
    # --------------------------------------------------

    features["url_length"] = len(full)
    features["domain_length"] = len(domain)
    features["path_length"] = len(path)
    features["query_length"] = len(query)

    # --------------------------------------------------
    # structure
    # --------------------------------------------------

    features["subdomain_count"] = len(subdomain.split(".")) if subdomain else 0

    features["path_depth"] = path.count("/")

    features["query_param_count"] = len(parse_qs(query))

    features["has_https"] = 1.0 if parsed.scheme == "https" else 0.0

    # --------------------------------------------------
    # character statistics
    # --------------------------------------------------

    features["dot_count"] = _count(full, ".")
    features["hyphen_count"] = _count(full, "-")
    features["underscore_count"] = _count(full, "_")
    features["at_count"] = _count(full, "@")
    features["percent_count"] = _count(full, "%")

    url_len = max(len(full), 1)

    features["digit_ratio"] = sum(c.isdigit() for c in full) / url_len
    features["letter_ratio"] = sum(c.isalpha() for c in full) / url_len
    features["special_ratio"] = sum(
        c in string.punctuation for c in full
    ) / url_len

    # --------------------------------------------------
    # entropy
    # --------------------------------------------------

    features["url_entropy"] = round(_entropy(full), 4)
    features["domain_entropy"] = round(_entropy(domain), 4)

    # --------------------------------------------------
    # flags
    # --------------------------------------------------

    features["has_ip_address"] = 1.0 if contains_ip_address(full) else 0.0

    features["has_port"] = 1.0 if _has_port(url) else 0.0

    features["is_free_hosting"] = 1.0 if any(
        domain.endswith(host) for host in FREE_HOSTING_DOMAINS
    ) else 0.0

    features["has_suspicious_tld"] = 1.0 if suffix in SUSPICIOUS_TLDS else 0.0

    # --------------------------------------------------
    # keyword analysis
    # --------------------------------------------------

    features["suspicious_keyword_count"] = sum(
        1 for kw in _SUSPICIOUS_KEYWORDS if kw in full
    )

    # normalized keyword score
    features["keyword_ratio"] = (
        features["suspicious_keyword_count"] / max(len(_SUSPICIOUS_KEYWORDS), 1)
    )

    # --------------------------------------------------
    # brand impersonation
    # --------------------------------------------------

    # Only flag brand in subdomain/path if the brand does NOT match
    # the actual registered domain. e.g. paypal.evil.com → flag,
    # but www.paypal.com → safe.
    registered_domain = (ext.domain or "").lower()

    features["brand_in_subdomain"] = 1.0 if any(
        b in subdomain.lower() and b != registered_domain
        for b in BRAND_LIST
    ) else 0.0

    features["brand_in_path"] = 1.0 if any(
        f"/{b}" in path.lower() and b != registered_domain
        for b in BRAND_LIST
    ) else 0.0

    # --------------------------------------------------
    # domain age (optional)
    # --------------------------------------------------

    if include_whois:
        features["domain_age_days"] = float(_domain_age_days(domain))
    else:
        features["domain_age_days"] = -1.0

    # logger.info("Extracted %d features for %s", len(features), url[:80])

    return features


# --------------------------------------------------
# feature list helper
# --------------------------------------------------

def feature_names() -> List[str]:

    return list(extract_features("https://example.com").keys())