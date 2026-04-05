"""
Q-Shield — Landing Page Analyzer (Sandbox Preview)

Safely fetches the HTML of a resolved URL and inspects it for
phishing indicators without executing any JavaScript.

Checks:
    1. Login / credential forms
    2. Brand impersonation (brand name vs domain mismatch)
    3. Suspicious JavaScript patterns
    4. External resource mismatches

Safety rules:
    • No JS execution (static HTML parse only)
    • allow_redirects=False
    • max content size ≤ 1 MB
    • timeout ≤ 5 s
"""

import re
from typing import Dict, List, Set
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from qshield.config import (
    API_TIMEOUT,
    BRAND_LIST,
    MAX_PAGE_SIZE,
    USER_AGENT_DESKTOP,
)
from qshield.utils import get_logger, safe_get

logger = get_logger("page_analyzer")

# Suspicious JS patterns (case-insensitive search)
_SUSPICIOUS_JS = [
    r"document\.cookie",
    r"\.submit\s*\(",
    r"XMLHttpRequest",
    r"fetch\s*\(",
    r"eval\s*\(",
    r"atob\s*\(",
    r"document\.write",
    r"window\.location\s*=",
    r"encodeURIComponent",
    r"credentials",
]


def _has_login_form(soup: BeautifulSoup) -> bool:
    """Detect credential-harvesting forms."""
    password_fields = soup.find_all("input", attrs={"type": "password"})
    if password_fields:
        return True
    # Check for email/username + form combos
    forms = soup.find_all("form")
    for form in forms:
        inputs = form.find_all("input")
        for inp in inputs:
            name = (inp.get("name") or "").lower()
            type_ = (inp.get("type") or "").lower()
            if name in ("username", "user", "email", "login", "passwd", "password"):
                return True
            if type_ in ("email", "password"):
                return True
    return False


def _detect_page_brands(text: str) -> List[str]:
    """Find brand names mentioned in visible page text."""
    lower = text.lower()
    found = []
    for b in BRAND_LIST:
        # Require word boundary to avoid substring matches (e.g. 'sbi' in 'lesbian')
        pattern = r"\b" + re.escape(b) + r"\b"
        if re.search(pattern, lower):
            found.append(b)
    return found


def _check_suspicious_scripts(soup: BeautifulSoup) -> List[str]:
    """Return list of suspicious JS pattern names found."""
    scripts = soup.find_all("script")
    all_js = " ".join(s.get_text() for s in scripts)
    if not all_js:
        return []
    found = []
    for pattern in _SUSPICIOUS_JS:
        if re.search(pattern, all_js, re.IGNORECASE):
            found.append(pattern)
    return found


def _check_external_resources(soup: BeautifulSoup, page_domain: str) -> Dict:
    """Check for external resource loading from unrelated domains."""
    external_domains: Set[str] = set()

    for tag in soup.find_all(["script", "link", "img", "iframe"]):
        src = tag.get("src") or tag.get("href") or ""
        if src.startswith(("http://", "https://")):
            try:
                host = urlparse(src).hostname or ""
                if host and not host.endswith(page_domain):
                    external_domains.add(host)
            except Exception:
                pass

    # Check forms posting to external domains
    for form in soup.find_all("form"):
        action = form.get("action") or ""
        if action.startswith(("http://", "https://")):
            try:
                host = urlparse(action).hostname or ""
                if host and not host.endswith(page_domain):
                    external_domains.add(host)
            except Exception:
                pass

    return {
        "external_domain_count": len(external_domains),
        "external_domains": list(external_domains)[:10],
        "has_mismatch": len(external_domains) > 3,
    }


def analyze_page(url: str) -> Dict:
    """
    Analyze the landing page at *url* for phishing indicators.

    Returns
    -------
    dict
        {
            "login_form_detected":    bool,
            "brand_detected":         str | None,
            "domain_match":           bool,
            "suspicious_scripts":     bool,
            "suspicious_patterns":    list[str],
            "external_resources":     bool,
            "external_details":       dict,
            "page_risk_score":        int (0-30),
            "error":                  str | None,
        }
    """
    result = {
        "login_form_detected": False,
        "brand_detected": None,
        "domain_match": True,
        "suspicious_scripts": False,
        "suspicious_patterns": [],
        "external_resources": False,
        "external_details": {},
        "page_risk_score": 0,
        "error": None,
    }

    # Safe fetch (no redirects, size-limited, timeout-limited)
    resp = safe_get(
        url,
        timeout=API_TIMEOUT,
        headers={"User-Agent": USER_AGENT_DESKTOP},
        allow_redirects=False,
        max_size=MAX_PAGE_SIZE,
    )
    if resp is None:
        result["error"] = "Failed to fetch page"
        return result

    # If redirect, follow manually once (but only once for safety)
    if resp.status_code in (301, 302, 303, 307, 308):
        location = resp.headers.get("Location", "")
        if location:
            resp = safe_get(
                location,
                timeout=API_TIMEOUT,
                headers={"User-Agent": USER_AGENT_DESKTOP},
                allow_redirects=False,
                max_size=MAX_PAGE_SIZE,
            )
            if resp is None:
                result["error"] = "Redirect target unreachable"
                return result

    try:
        soup = BeautifulSoup(resp.text, "html.parser")
    except Exception as exc:
        result["error"] = f"HTML parse error: {exc}"
        return result

    page_domain = urlparse(url).hostname or ""
    score = 0

    # 1. Login form detection
    if _has_login_form(soup):
        result["login_form_detected"] = True
        score += 10

    # 2. Brand impersonation
    visible_text = soup.get_text(separator=" ", strip=True)
    brands = _detect_page_brands(visible_text)
    if brands:
        result["brand_detected"] = brands[0]
        # Check if brand matches domain
        if brands[0].replace(" ", "") not in page_domain.lower():
            result["domain_match"] = False
            score += 10

    # 3. Suspicious scripts
    patterns = _check_suspicious_scripts(soup)
    if patterns:
        result["suspicious_scripts"] = True
        result["suspicious_patterns"] = patterns
        score += 5

    # 4. External resources
    ext = _check_external_resources(soup, page_domain)
    result["external_details"] = ext
    if ext["has_mismatch"]:
        result["external_resources"] = True
        score += 5

    result["page_risk_score"] = min(score, 30)

    logger.info(
        "Page analysis for %s: login_form=%s, brand=%s, match=%s, score=%d",
        url[:60],
        result["login_form_detected"],
        result["brand_detected"],
        result["domain_match"],
        result["page_risk_score"],
    )
    return result
