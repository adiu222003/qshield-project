"""
Q-Shield — Shared Utilities

Logging setup, safe HTTP helpers, and common validation functions
used across multiple modules.
"""

import logging
import re
from typing import Optional

import requests
import validators

from qshield.config import API_TIMEOUT, USER_AGENT_DESKTOP


# ── Logging ──────────────────────────────────────────────────

def get_logger(name: str) -> logging.Logger:
    """Return a consistently configured logger."""
    logger = logging.getLogger(f"qshield.{name}")
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


# ── Safe HTTP ────────────────────────────────────────────────

def safe_get(
    url: str,
    *,
    timeout: int = API_TIMEOUT,
    headers: Optional[dict] = None,
    allow_redirects: bool = True,
    max_size: int = 1_048_576,
) -> Optional[requests.Response]:
    """
    Perform a GET request with safety guards:
    - enforced timeout
    - max content-length check
    - graceful failure (returns None)
    """
    logger = get_logger("http")
    default_headers = {"User-Agent": USER_AGENT_DESKTOP}
    if headers:
        default_headers.update(headers)
    try:
        resp = requests.get(
            url,
            headers=default_headers,
            timeout=timeout,
            allow_redirects=allow_redirects,
            stream=True,
        )
        # Check content-length header before downloading body
        content_length = resp.headers.get("Content-Length")
        if content_length and int(content_length) > max_size:
            logger.warning("Response too large (%s bytes), skipping", content_length)
            resp.close()
            return None
        # Read body (limited)
        resp._content = resp.raw.read(max_size + 1)
        if len(resp.content) > max_size:
            logger.warning("Downloaded content exceeds %d bytes, truncated", max_size)
            resp._content = resp._content[:max_size]
        return resp
    except requests.RequestException as exc:
        logger.warning("HTTP request failed for %s: %s", url, exc)
        return None


# ── URL Validation ───────────────────────────────────────────

def is_valid_url(url: str) -> bool:
    """Check whether *url* looks like a valid HTTP(S) URL."""
    if not url:
        return False
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return bool(validators.url(url))


def normalize_url(url: str) -> str:
    """Ensure URL has a scheme prefix."""
    if url and not url.startswith(("http://", "https://")):
        return "http://" + url
    return url


def contains_ip_address(text: str) -> bool:
    """Return True if *text* contains an IPv4 literal."""
    return bool(re.search(
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text
    ))
