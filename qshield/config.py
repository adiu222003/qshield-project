"""
Q-Shield — Centralized Configuration

All magic numbers, API keys, brand lists, risk weights, and
tuneable thresholds live here so every other module imports
from one place.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ── Paths ────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "qshield_model.joblib"
HASH_DB_PATH = DATA_DIR / "malicious_hashes.json"
BLACKLIST_PATH = DATA_DIR / "blacklist.txt"
DATASET_PATH = DATA_DIR / "dataset.csv"
SCAN_DB_PATH = DATA_DIR / "scan_history.db"

# ── Network ──────────────────────────────────────────────────
API_TIMEOUT = 10                   # seconds
MAX_REDIRECTS = 10
MAX_PAGE_SIZE = 1_048_576          # 1 MB
USER_AGENT_DESKTOP = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
USER_AGENT_MOBILE = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) "
    "Version/17.4 Mobile/15E148 Safari/604.1"
)

# ── External API Keys (set via env vars) ─────────────────────
VIRUSTOTAL_API_KEY = os.getenv("VIRUSTOTAL_API_KEY", "")
GOOGLE_SAFE_BROWSING_KEY = os.getenv("GOOGLE_SAFE_BROWSING_KEY", "")
ANYRUN_API_KEY = os.getenv("ANYRUN_API_KEY", "")

# ── Brand Detection ─────────────────────────────────────────
BRAND_LIST = [
    "paypal", "microsoft", "google", "amazon", "apple",
    "facebook", "instagram", "netflix", "sbi", "icici",
    "hdfc", "chase", "wells fargo", "bank of america",
    "dropbox", "linkedin", "twitter", "whatsapp", "telegram",
    "yahoo", "outlook", "office365", "adobe", "dhl",
    "fedex", "usps", "spotify", "zoom", "coinbase",
]

URGENCY_KEYWORDS = [
    "verify", "urgent", "login", "confirm", "suspend",
    "expire", "update", "secure", "alert", "unlock",
    "validate", "immediately", "unauthorized", "restricted",
    "action required", "click here", "reset password",
]

# ── Free Hosting / Suspicious TLDs ──────────────────────────
FREE_HOSTING_DOMAINS = [
    "000webhostapp.com", "weebly.com", "wixsite.com",
    "blogspot.com", "wordpress.com", "herokuapp.com",
    "netlify.app", "vercel.app", "pages.dev",
    "firebaseapp.com", "web.app", "glitch.me",
]

SUSPICIOUS_TLDS = [
    "xyz", "top", "club", "online", "site", "icu",
    "buzz", "tk", "ml", "ga", "cf", "gq",
]

# ── Short-Link Services ─────────────────────────────────────
SHORT_URL_SERVICES = [
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly",
    "is.gd", "buff.ly", "rebrand.ly", "bl.ink", "cutt.ly",
    "shorturl.at", "tiny.cc",
]

# ── Risk Aggregation Weights ────────────────────────────────
RISK_WEIGHTS = {
    "ml":             40,
    "url_heuristic":  35,
    "ocr":            15,
    "reputation":     10,
}

# ── Classification Thresholds ────────────────────────────────
THRESHOLD_SAFE = 30
THRESHOLD_WARNING = 60
# anything above THRESHOLD_WARNING → DANGEROUS

# ── Cloaking ─────────────────────────────────────────────────
CLOAKING_SIMILARITY_THRESHOLD = 0.85

# ── OCR Fuzzy Matching ───────────────────────────────────────
FUZZY_MATCH_THRESHOLD = 80  # fuzzywuzzy score 0-100

# ── ML ───────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ── Trusted Domains (whitelist) ──────────────────────────────
TRUSTED_DOMAINS = [
    "google.com", "youtube.com", "facebook.com", "microsoft.com",
    "github.com", "wikipedia.org", "amazon.com", "apple.com",
    "linkedin.com", "twitter.com", "instagram.com", "reddit.com",
    "netflix.com", "zoom.us", "dropbox.com", "spotify.com",
    "stackoverflow.com", "medium.com", "yahoo.com", "bing.com",
]
