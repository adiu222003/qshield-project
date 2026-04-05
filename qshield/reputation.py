"""
Q-Shield — URL Reputation Module

Checks a URL against multiple reputation sources:
    1. VirusTotal API
    2. Google Safe Browsing API
    3. ANY.RUN Threat Intelligence Lookup API
    4. Local blacklist file

Results are cached in-memory to avoid API rate-limit issues.
"""

import base64
import hashlib
import time
from pathlib import Path
from typing import Dict, Optional, Set
from urllib.parse import urlparse

import requests

from qshield.config import (
    API_TIMEOUT,
    BLACKLIST_PATH,
    VIRUSTOTAL_API_KEY,
    GOOGLE_SAFE_BROWSING_KEY,
    ANYRUN_API_KEY,
)
from qshield.utils import get_logger

logger = get_logger("reputation")

# ── In-memory cache ──────────────────────────────────────────
_cache: Dict[str, Dict] = {}
_CACHE_TTL = 3600  # seconds


def _cache_key(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()


def _get_cached(url: str) -> Optional[Dict]:
    key = _cache_key(url)
    entry = _cache.get(key)
    if entry and (time.time() - entry["ts"]) < _CACHE_TTL:
        return entry["data"]
    return None


def _set_cache(url: str, data: Dict) -> None:
    _cache[_cache_key(url)] = {"data": data, "ts": time.time()}


# ── Local blacklist ──────────────────────────────────────────

_blacklist: Optional[Set[str]] = None


def _load_blacklist(path: Path = BLACKLIST_PATH) -> Set[str]:
    global _blacklist
    if _blacklist is not None:
        return _blacklist
    _blacklist = set()
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    _blacklist.add(line.lower())
    logger.info("Loaded %d domains from local blacklist", len(_blacklist))
    return _blacklist


def check_local_blacklist(url: str) -> bool:
    """Return True if the URL's domain is in the local blacklist."""
    blacklist = _load_blacklist()
    try:
        hostname = urlparse(url).hostname or ""
        return hostname.lower() in blacklist
    except Exception:
        return False


# ── VirusTotal ───────────────────────────────────────────────

def check_virustotal(url: str) -> Dict:
    """
    Query VirusTotal URL scan API.

    Returns {"flagged": bool, "positives": int, "total": int, "error": str|None}.
    """
    result = {"flagged": False, "positives": 0, "total": 0, "error": None}
    if not VIRUSTOTAL_API_KEY:
        result["error"] = "No API key configured"
        return result

    try:
        # VT v3 uses base64-encoded URL as identifier
        url_id = base64.urlsafe_b64encode(url.encode()).decode().rstrip("=")
        headers = {"x-apikey": VIRUSTOTAL_API_KEY}
        resp = requests.get(
            f"https://www.virustotal.com/api/v3/urls/{url_id}",
            headers=headers,
            timeout=API_TIMEOUT,
        )
        if resp.status_code == 200:
            data = resp.json()
            stats = data.get("data", {}).get("attributes", {}).get(
                "last_analysis_stats", {}
            )
            positives = stats.get("malicious", 0) + stats.get("suspicious", 0)
            total = sum(stats.values()) if stats else 0
            result["positives"] = positives
            result["total"] = total
            result["flagged"] = positives > 0
        elif resp.status_code == 404:
            # URL not yet scanned — submit it
            requests.post(
                "https://www.virustotal.com/api/v3/urls",
                headers=headers,
                data={"url": url},
                timeout=API_TIMEOUT,
            )
            result["error"] = "URL submitted for first scan"
        else:
            result["error"] = f"HTTP {resp.status_code}"
    except requests.exceptions.Timeout:
        result["error"] = "Connection timed out"
        logger.warning("VirusTotal check timed out")
    except requests.RequestException as exc:
        result["error"] = "Network error"
        logger.warning("VirusTotal check failed: %s", exc)

    return result


# ── Google Safe Browsing ─────────────────────────────────────

def check_google_safe_browsing(url: str) -> Dict:
    """
    Query Google Safe Browsing Lookup API v4.

    Returns {"flagged": bool, "threats": list[str], "error": str|None}.
    """
    result = {"flagged": False, "threats": [], "error": None}
    if not GOOGLE_SAFE_BROWSING_KEY:
        result["error"] = "No API key configured"
        return result

    body = {
        "client": {"clientId": "qshield", "clientVersion": "1.0.0"},
        "threatInfo": {
            "threatTypes": [
                "MALWARE",
                "SOCIAL_ENGINEERING",
                "UNWANTED_SOFTWARE",
                "POTENTIALLY_HARMFUL_APPLICATION",
            ],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}],
        },
    }
    try:
        resp = requests.post(
            "https://safebrowsing.googleapis.com/v4/threatMatches:find",
            params={"key": GOOGLE_SAFE_BROWSING_KEY},
            json=body,
            timeout=API_TIMEOUT,
        )
        if resp.status_code == 200:
            data = resp.json()
            matches = data.get("matches", [])
            if matches:
                result["flagged"] = True
                result["threats"] = [m.get("threatType", "") for m in matches]
        else:
            result["error"] = f"HTTP {resp.status_code}"
    except requests.exceptions.Timeout:
        result["error"] = "Connection timed out"
        logger.warning("Google Safe Browsing check timed out")
    except requests.RequestException as exc:
        result["error"] = "Network error"
        logger.warning("Google Safe Browsing check failed: %s", exc)

    return result


# ── ANY.RUN Threat Intelligence Lookup ───────────────────────

def check_anyrun(url: str) -> Dict:
    """
    Query ANY.RUN TI Lookup API to check if a URL has been
    previously analyzed and flagged as malicious/suspicious.

    Returns {"flagged": bool, "verdict": str|None, "threats": list, "error": str|None}.
    """
    result = {"flagged": False, "verdict": None, "threats": [], "error": None}
    if not ANYRUN_API_KEY:
        result["error"] = "No API key configured"
        return result

    try:
        from datetime import datetime, timedelta

        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")

        headers = {
            "Authorization": f"API-Key {ANYRUN_API_KEY}",
            "Content-Type": "application/json",
        }
        body = {
            "query": f'url:"{url}"',
            "startDate": start_date,
            "endDate": end_date,
        }
        resp = requests.post(
            "https://api.any.run/v1/intelligence/api/search",
            headers=headers,
            json=body,
            timeout=API_TIMEOUT,
        )
        if resp.status_code == 200:
            data = resp.json()
            tasks = data.get("data", {}).get("tasks", [])
            if tasks:
                # Check verdicts from analysis results
                threat_names = set()
                highest_threat = None
                for task in tasks:
                    verdict = task.get("threatLevel", "").lower()
                    if verdict in ("malicious", "suspicious"):
                        result["flagged"] = True
                        if verdict == "malicious":
                            highest_threat = "malicious"
                        elif highest_threat != "malicious":
                            highest_threat = "suspicious"
                    # Collect threat names
                    tname = task.get("threatName")
                    if tname:
                        threat_names.add(tname)
                result["verdict"] = highest_threat
                result["threats"] = list(threat_names)[:5]  # top 5
            # else: URL not found in ANY.RUN database (clean / unknown)
        elif resp.status_code == 401:
            result["error"] = "Invalid API key"
        elif resp.status_code == 403:
            result["error"] = "API quota exceeded"
        else:
            result["error"] = f"HTTP {resp.status_code}"
    except requests.exceptions.Timeout:
        result["error"] = "Connection timed out"
        logger.warning("ANY.RUN check timed out")
    except requests.RequestException as exc:
        result["error"] = "Network error"
        logger.warning("ANY.RUN check failed: %s", exc)

    return result


# ── Unified Reputation Check ─────────────────────────────────

def check_reputation(url: str) -> Dict:
    """
    Run all reputation checks and return a combined result.

    Returns
    -------
    dict
        {
            "blacklisted":        bool,
            "virustotal":         dict,
            "google_safe":        dict,
            "anyrun":             dict,
            "reputation_score":   float (0.0–1.0, higher = more risky),
        }
    """
    cached = _get_cached(url)
    if cached:
        logger.info("Returning cached reputation for %s", url)
        return cached

    bl = check_local_blacklist(url)
    vt = check_virustotal(url)
    gs = check_google_safe_browsing(url)
    ar = check_anyrun(url)

    score = 0.0
    if bl:
        score += 0.3
    if vt["flagged"]:
        score += 0.25
    if gs["flagged"]:
        score += 0.25
    if ar["flagged"]:
        score += 0.2

    result = {
        "blacklisted": bl,
        "virustotal": vt,
        "google_safe": gs,
        "anyrun": ar,
        "reputation_score": min(round(score, 4), 1.0),
    }
    _set_cache(url, result)
    logger.info(
        "Reputation check: blacklisted=%s, VT=%s, GSB=%s, ANY.RUN=%s, score=%.2f",
        bl, vt["flagged"], gs["flagged"], ar["flagged"], score,
    )
    return result
