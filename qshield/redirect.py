"""
Q-Shield — Redirect Resolver

Follows HTTP redirect chains to uncover the true destination URL.
Detects URL-shortener services (bit.ly, tinyurl, etc.) and
enforces a configurable maximum depth to avoid infinite loops.
"""

from typing import Dict, List, Optional
from urllib.parse import urlparse

import requests

from qshield.config import (
    API_TIMEOUT,
    MAX_REDIRECTS,
    SHORT_URL_SERVICES,
    USER_AGENT_DESKTOP,
)
from qshield.utils import get_logger, normalize_url

logger = get_logger("redirect")


def is_short_url(url: str) -> bool:
    """Return True if the URL belongs to a known shortener service."""
    try:
        host = urlparse(url).hostname or ""
        return any(host.endswith(svc) for svc in SHORT_URL_SERVICES)
    except Exception:
        return False


def resolve_redirects(
    url: str,
    *,
    max_depth: int = MAX_REDIRECTS,
    timeout: int = API_TIMEOUT,
) -> Dict:
    """
    Follow the redirect chain for *url*.

    Returns
    -------
    dict
        {
            "original_url":   str,
            "final_url":      str,
            "redirect_chain": list[str],
            "is_shortened":   bool,
            "hop_count":      int,
        }
    """
    url = normalize_url(url)
    chain: List[str] = [url]
    seen = {url}           # ← detect redirect loops
    current = url
    shortened = is_short_url(url)

    headers = {"User-Agent": USER_AGENT_DESKTOP}

    for _ in range(max_depth):
        try:
            resp = requests.head(
                current,
                headers=headers,
                allow_redirects=False,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            logger.warning("Redirect resolution failed at %s: %s", current, exc)
            break

        if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location", "")
            if not location:
                break
            location = normalize_url(location)
            # Loop detection
            if location in seen:
                logger.warning("Redirect loop detected at %s", location)
                break
            seen.add(location)
            chain.append(location)
            if is_short_url(location):
                shortened = True
            current = location
        else:
            break

    result = {
        "original_url": url,
        "final_url": current,
        "redirect_chain": chain,
        "is_shortened": shortened,
        "hop_count": len(chain) - 1,
    }
    logger.info(
        "Resolved %s → %s (%d hops, shortened=%s)",
        url, current, result["hop_count"], shortened,
    )
    return result
