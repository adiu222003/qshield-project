"""
Q-Shield — Dataset Ingestion Script

Builds data/dataset.csv from multiple sources:

    Benign:
        • Tranco Top Sites (first 3000 domains)
        • Kaggle benign URLs
        • Curated safe URL list

    Malicious:
        • Kaggle phishing URLs
        • PhishTank verified phishing URLs
        • OpenPhish feed URLs
        • Typosquatting URLs (synthetic)
        • Curated + synthetic phishing URLs

Features:
    • Downloads Tranco list and caches it locally
    • Loads real-world datasets from data/external/
    • Works offline after first download
    • Deduplicates by normalized URL
    • Balances classes (≈ equal benign and malicious)
    • Logs per-source and final dataset statistics

Usage:
    python -m scripts.ingest_dataset
"""

import csv
import io
import os
import random
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import urlparse

# Reproducible dataset generation (important for research)
random.seed(42)

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qshield.config import DATASET_PATH, DATA_DIR
from qshield.utils import get_logger

logger = get_logger("ingest")

# ── Paths ────────────────────────────────────────────────────
EXTERNAL_DIR = DATA_DIR / "external"
TRANCO_ZIP_URL = "https://tranco-list.eu/top-1m.csv.zip"
TRANCO_CACHE_PATH = DATA_DIR / "tranco_top1m.csv"
TRANCO_DOMAINS_TO_USE = 3000


# ═══════════════════════════════════════════════════════════
# URL Helpers
# ═══════════════════════════════════════════════════════════

def _normalize_url(url: str) -> str:
    """Normalize URL for deduplication (lowercase, strip trailing /)."""
    p = urlparse(url.strip().lower())
    return f"{p.scheme}://{p.netloc}{p.path}".rstrip("/")


def _valid_url(url: str) -> bool:
    """Check if a URL has a valid scheme and netloc."""
    try:
        p = urlparse(url.strip())
        return bool(p.scheme in ("http", "https") and p.netloc)
    except Exception:
        return False


def _ensure_scheme(url: str) -> str:
    """Prepend http:// if no scheme present."""
    url = url.strip()
    if not url.startswith("http://") and not url.startswith("https://"):
        url = "http://" + url
    return url


# ═══════════════════════════════════════════════════════════
# Tranco Top Sites (Benign)
# ═══════════════════════════════════════════════════════════

def _download_tranco() -> Path:
    """Download the Tranco top-1M list and cache locally."""
    if TRANCO_CACHE_PATH.exists():
        logger.info("Using cached Tranco list: %s", TRANCO_CACHE_PATH)
        return TRANCO_CACHE_PATH

    logger.info("Downloading Tranco top-1M list from %s …", TRANCO_ZIP_URL)
    try:
        resp = requests.get(TRANCO_ZIP_URL, timeout=30, stream=True)
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                raise ValueError("No CSV file found inside Tranco ZIP")
            csv_bytes = zf.read(csv_names[0])

        TRANCO_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        TRANCO_CACHE_PATH.write_bytes(csv_bytes)
        logger.info("Tranco list cached to %s (%d bytes)", TRANCO_CACHE_PATH, len(csv_bytes))
        return TRANCO_CACHE_PATH

    except Exception as exc:
        logger.warning("Failed to download Tranco list: %s", exc)
        return TRANCO_CACHE_PATH


def _load_tranco(count: int = TRANCO_DOMAINS_TO_USE) -> List[Tuple[str, int]]:
    """Load the first *count* Tranco domains as benign URLs."""
    path = _download_tranco()
    if not path.exists():
        logger.warning("Tranco cache not found; skipping")
        return []

    _SKIP_PREFIXES = (
        "cdn.", "img.", "images.", "static.", "assets.",
        "tracking.", "pixel.", "analytics.", "ad.", "ads.",
        "cdn-", "ssl.", "ns1.", "ns2.",
    )

    rows = []
    skipped = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if len(row) >= 2:
                domain = row[1].strip()
            elif len(row) == 1:
                domain = row[0].strip()
            else:
                continue
            if not domain or "." not in domain:
                continue
            if any(domain.lower().startswith(p) for p in _SKIP_PREFIXES):
                skipped += 1
                continue
            rows.append((f"https://{domain}", 0))
            if len(rows) >= count:
                break

    logger.info("  Tranco       : %d benign URLs loaded (skipped %d CDN/tracking)", len(rows), skipped)
    return rows


# ═══════════════════════════════════════════════════════════
# Kaggle URL Dataset
# ═══════════════════════════════════════════════════════════

def _load_kaggle() -> Tuple[List[Tuple[str, int]], Dict[str, int]]:
    """
    Load Kaggle phishing URL dataset.

    Expected format: CSV with columns 'url' and 'type'.
    Type values: 'benign', 'phishing', 'defacement', 'malware'.

    Returns (rows, stats_dict).
    """
    path = EXTERNAL_DIR / "kaggle_urls.csv"
    if not path.exists():
        logger.warning("  Kaggle       : file not found at %s", path)
        return [], {}

    rows = []
    stats: Dict[str, int] = {}

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)

        # Detect the label column name ('type' or 'url_type')
        fieldnames = reader.fieldnames or []
        label_col = None
        for candidate in ["type", "url_type", "label"]:
            if candidate in fieldnames:
                label_col = candidate
                break

        if label_col is None:
            logger.warning("  Kaggle       : no label column found in %s (columns: %s)", path, fieldnames)
            return [], {}

        url_col = None
        for candidate in ["url", "URL", "urls"]:
            if candidate in fieldnames:
                url_col = candidate
                break

        if url_col is None:
            logger.warning("  Kaggle       : no URL column found in %s (columns: %s)", path, fieldnames)
            return [], {}

        for r in reader:
            raw_url = r.get(url_col, "").strip()
            label_str = r.get(label_col, "").strip().lower()

            if not raw_url:
                continue

            url = _ensure_scheme(raw_url)
            if not _valid_url(url):
                continue

            # Map label string to integer
            if label_str == "benign":
                label = 0
            elif label_str in ("phishing", "defacement", "malware"):
                label = 1
            else:
                continue  # skip unknown labels

            stats[label_str] = stats.get(label_str, 0) + 1
            rows.append((url, label))

    logger.info("  Kaggle       : %d URLs loaded (breakdown: %s)", len(rows), stats)
    return rows, stats


# ═══════════════════════════════════════════════════════════
# PhishTank Dataset
# ═══════════════════════════════════════════════════════════

def _load_phishtank() -> List[Tuple[str, int]]:
    """
    Load PhishTank verified phishing URLs.

    Expected format: CSV with columns including 'url'.
    Full columns: phish_id,url,phish_detail_url,submission_time,
                  verified,verification_time,online,target
    """
    # Try both filenames (phishtank.csv and phistank.csv — common typo)
    path = EXTERNAL_DIR / "phishtank.csv"
    if not path.exists():
        path = EXTERNAL_DIR / "phistank.csv"
    if not path.exists():
        logger.warning("  PhishTank    : file not found in %s", EXTERNAL_DIR)
        return []

    rows = []
    skipped = 0

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []

        # Find URL column
        url_col = None
        for candidate in ["url", "phish_url", "URL"]:
            if candidate in fieldnames:
                url_col = candidate
                break

        if url_col is None:
            logger.warning("  PhishTank    : no URL column found (columns: %s)", fieldnames)
            return []

        for r in reader:
            url = r.get(url_col, "").strip()
            if not url:
                continue
            if not _valid_url(url):
                skipped += 1
                continue
            rows.append((url, 1))  # all PhishTank entries are phishing

    logger.info("  PhishTank    : %d phishing URLs loaded (skipped %d invalid)", len(rows), skipped)
    return rows


# ═══════════════════════════════════════════════════════════
# OpenPhish Dataset
# ═══════════════════════════════════════════════════════════

def _load_openphish() -> List[Tuple[str, int]]:
    """
    Load OpenPhish feed URLs. Plain text, one URL per line.
    """
    path = EXTERNAL_DIR / "openphish.txt"
    if not path.exists():
        logger.warning("  OpenPhish    : file not found at %s", path)
        return []

    rows = []
    skipped = 0

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            url = line.strip()
            if not url or url.startswith("#"):
                continue
            if not _valid_url(url):
                skipped += 1
                continue
            rows.append((url, 1))

    if not rows:
        logger.warning("  OpenPhish    : file is EMPTY (0 URLs) — populate data/external/openphish.txt")
    else:
        logger.info("  OpenPhish    : %d phishing URLs loaded (skipped %d invalid)", len(rows), skipped)
    return rows


# ═══════════════════════════════════════════════════════════
# Curated + Synthetic URLs
# ═══════════════════════════════════════════════════════════

CURATED_BENIGN_URLS = [
    "https://www.google.com", "https://www.microsoft.com",
    "https://www.github.com", "https://www.stackoverflow.com",
    "https://www.wikipedia.org", "https://www.python.org",
    "https://www.apple.com", "https://www.amazon.com",
    "https://www.netflix.com", "https://www.linkedin.com",
    "https://www.youtube.com", "https://www.reddit.com",
    "https://www.twitter.com", "https://www.facebook.com",
    "https://www.instagram.com", "https://www.medium.com",
    "https://www.dropbox.com", "https://www.zoom.us",
    "https://mail.google.com", "https://drive.google.com",
    "https://docs.python.org/3/", "https://numpy.org",
    "https://pandas.pydata.org", "https://www.bbc.com/news",
    "https://www.nytimes.com", "https://www.reuters.com",
]

CURATED_PHISHING_URLS = [
    "http://verify-account-security.net/update/credentials",
    "http://update-paypal-info.com/secure/login",
    "http://secure-login-microsoft.tk/auth",
    "http://apple-id-verify.ml/account/suspend",
    "http://amazon-order-confirm.cf/track?id=12345",
    "http://192.168.1.100/banking/login.php",
    "http://credential-harvest.xyz/form.html",
    "http://free-gift-cards.online/claim",
    "http://account-locked-alert.top/unlock",
    "http://netflix-billing-update.icu/payment",
    "http://sbi-kyc-update.club/form",
    "http://icici-netbanking-alert.xyz/otp",
    "http://hdfc-card-blocked.top/reactivate",
    "http://chase-fraud-alert.ml/secure",
    "http://wells-fargo-update.ga/login",
    "http://dhl-package-delivery.cf/track",
    "http://fedex-shipment.tk/confirm",
    "http://usps-delivery-failed.gq/reschedule",
    "http://coinbase-verification.icu/kyc",
    "http://linkedin-profile-view.club/login",
]


def _generate_typosquat_urls(count: int = 50) -> List[Tuple[str, int]]:
    """Generate typosquatting URLs mimicking real brands."""
    typosquats = [
        "g00gle.com", "googie.com", "go0gle.net", "gogle.com",
        "google-login.net", "google-verify.tk",
        "paypa1.com", "paypal-secure.xyz", "pay-pal.ml",
        "paypal-update.online", "paypai.com",
        "micr0soft.com", "mircosoft.com", "microsoft-login.tk",
        "microsft.net", "micro-soft.xyz", "microsoft-verify.online",
        "app1e.com", "apple-id.ml", "appie.com",
        "apple-support.xyz", "apple-verify.tk",
        "amaz0n.com", "arnazon.com", "amazon-order.cf",
        "amazon-delivery.gq", "amzon.net",
        "netfllx.com", "netflix-billing.top", "netf1ix.com",
        "chase-secure.ml", "wellsfarg0.com", "sbi-online.xyz",
        "icici-bank.top", "hdfc-netbanking.club",
    ]
    paths = ["/login", "/verify", "/account", "/signin",
             "/secure/update", "/auth/confirm"]
    rows = []
    for domain in typosquats[:count]:
        path = random.choice(paths)
        rows.append((f"http://{domain}{path}", 1))
    return rows


def _generate_synthetic_phishing(count: int) -> List[Tuple[str, int]]:
    """Generate synthetic phishing-like URLs."""
    brands = [
        "paypal", "microsoft", "google", "apple", "amazon", "netflix",
        "facebook", "instagram", "linkedin", "chase", "wellsfargo",
        "bankofamerica", "sbi", "icici", "hdfc", "coinbase", "dropbox",
    ]
    actions = [
        "login", "verify", "update", "secure", "confirm", "reset",
        "validate", "suspend", "unlock", "reactivate", "authenticate",
    ]
    tlds = [".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".online",
            ".icu", ".buzz", ".club", ".site"]
    paths = [
        "/auth", "/account", "/form.php", "/signin", "/credential",
        "/otp", "/payment", "/verify.html", "/secure/login",
        "/update/info", "/reset-password", "/confirm-identity",
        "/login/account/update/secure/verify/index.php",
        "/auth/credential/submit/validate.html",
        "/secure/account/confirm/identity/step1",
        "/webapps/auth/protocol/openidconnect/v1/authorize",
        "/signin/v2/challenge/password/empty",
        "/account/recovery/verify?token=abc123&redirect=home",
    ]
    separators = ["-", ".", ""]

    rows = []
    seen = set()
    for _ in range(count * 2):
        if len(rows) >= count:
            break
        brand = random.choice(brands)
        action = random.choice(actions)
        tld = random.choice(tlds)
        path = random.choice(paths)
        sep = random.choice(separators)
        num = random.randint(1, 9999)
        url = f"http://{brand}{sep}{action}{sep}{num}{tld}{path}"
        if url not in seen:
            seen.add(url)
            rows.append((url, 1))
    return rows


def _generate_synthetic_benign(count: int) -> List[Tuple[str, int]]:
    """Generate synthetic benign-looking URLs for supplementation."""
    domains = [
        "docs.google.com", "en.wikipedia.org", "stackoverflow.com",
        "github.com", "pypi.org", "npmjs.com", "medium.com",
        "dev.to", "arxiv.org", "scholar.google.com",
        "news.ycombinator.com", "readthedocs.io", "crates.io",
        "hub.docker.com", "kaggle.com", "coursera.org",
    ]
    paths = ["/", "/about", "/help", "/docs", "/search?q=python",
             "/blog", "/pricing", "/careers", "/contact", "/faq"]

    rows = []
    seen = set()
    for _ in range(count * 2):
        if len(rows) >= count:
            break
        domain = random.choice(domains)
        path = random.choice(paths)
        url = f"https://{domain}{path}"
        if url not in seen:
            seen.add(url)
            rows.append((url, 0))
    return rows


# ═══════════════════════════════════════════════════════════
# Main Ingestion Logic
# ═══════════════════════════════════════════════════════════

def ingest(output: Path = DATASET_PATH) -> None:
    """
    Build the training dataset from all available sources:
        1. Tranco top 3000 domains → benign
        2. Kaggle URL dataset → benign + phishing
        3. PhishTank verified URLs → phishing
        4. OpenPhish feed → phishing
        5. Curated + typosquatting + synthetic → supplement
        6. Deduplicate by normalized URL
        7. Balance classes
        8. Shuffle and save to CSV
    """
    logger.info("=" * 60)
    logger.info("Q-Shield Dataset Ingestion")
    logger.info("=" * 60)

    benign_rows: List[Tuple[str, int]] = []
    malicious_rows: List[Tuple[str, int]] = []

    # ── 1. Tranco benign domains ─────────────────────────────
    logger.info("Loading source datasets:")
    tranco_rows = _load_tranco(TRANCO_DOMAINS_TO_USE)
    benign_rows.extend(tranco_rows)

    # ── 2. Kaggle URL dataset (benign + phishing) ────────────
    kaggle_rows, kaggle_stats = _load_kaggle()
    for url, label in kaggle_rows:
        if label == 0:
            benign_rows.append((url, 0))
        else:
            malicious_rows.append((url, 1))

    # ── 3. PhishTank verified phishing ───────────────────────
    phishtank_rows = _load_phishtank()
    malicious_rows.extend(phishtank_rows)

    # ── 4. OpenPhish feed ────────────────────────────────────
    openphish_rows = _load_openphish()
    malicious_rows.extend(openphish_rows)

    # ── 5. Curated lists ─────────────────────────────────────
    for url in CURATED_BENIGN_URLS:
        benign_rows.append((url, 0))
    for url in CURATED_PHISHING_URLS:
        malicious_rows.append((url, 1))

    # ── 6. Typosquatting URLs ────────────────────────────────
    typosquats = _generate_typosquat_urls(50)
    malicious_rows.extend(typosquats)
    logger.info("  Typosquats   : %d synthetic URLs", len(typosquats))

    # ── 7. Synthetic supplement (only if real data is sparse) ─
    logger.info("-" * 60)
    logger.info("Pre-dedup counts: %d benign, %d malicious", len(benign_rows), len(malicious_rows))

    # ── 8. Combine & Deduplicate ─────────────────────────────
    all_rows = benign_rows + malicious_rows

    seen_urls = set()
    deduped = []
    for url, label in all_rows:
        norm = _normalize_url(url)
        if norm not in seen_urls:
            seen_urls.add(norm)
            deduped.append((url.strip(), label))

    logger.info("After deduplication: %d unique URLs (removed %d duplicates)",
                len(deduped), len(all_rows) - len(deduped))

    # ── 9. Balance classes ───────────────────────────────────
    benign = [r for r in deduped if r[1] == 0]
    malicious = [r for r in deduped if r[1] == 1]

    logger.info("After dedup: %d benign, %d malicious", len(benign), len(malicious))

    # Supplement smaller class if heavily imbalanced
    if len(benign) < len(malicious) * 0.5:
        needed = len(malicious) - len(benign)
        extra = _generate_synthetic_benign(needed)
        benign.extend(extra)
        logger.info("Generated %d synthetic benign to supplement", len(extra))
    elif len(malicious) < len(benign) * 0.5:
        needed = len(benign) - len(malicious)
        extra = _generate_synthetic_phishing(needed)
        malicious.extend(extra)
        logger.info("Generated %d synthetic phishing to supplement", len(extra))

    min_size = min(len(benign), len(malicious))

    # Trim to balance
    random.shuffle(benign)
    random.shuffle(malicious)
    benign = benign[:min_size]
    malicious = malicious[:min_size]

    final = benign + malicious
    random.shuffle(final)

    # ── 10. Save ─────────────────────────────────────────────
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["url", "label"])
        writer.writerows(final)

    # ── 11. Log statistics ───────────────────────────────────
    total = len(final)
    n_benign = sum(1 for _, l in final if l == 0)
    n_malicious = sum(1 for _, l in final if l == 1)

    logger.info("=" * 60)
    logger.info("DATASET STATISTICS")
    logger.info("-" * 60)
    logger.info("  Total samples   : %d", total)
    logger.info("  Benign  (0)     : %d  (%.1f%%)", n_benign, 100 * n_benign / max(total, 1))
    logger.info("  Malicious (1)   : %d  (%.1f%%)", n_malicious, 100 * n_malicious / max(total, 1))
    logger.info("-" * 60)
    logger.info("  Source breakdown:")
    logger.info("    Tranco        : %d", len(tranco_rows))
    logger.info("    Kaggle        : %d (benign=%d, phishing=%d)",
                len(kaggle_rows),
                kaggle_stats.get("benign", 0),
                sum(v for k, v in kaggle_stats.items() if k != "benign"))
    logger.info("    PhishTank     : %d", len(phishtank_rows))
    logger.info("    OpenPhish     : %d", len(openphish_rows))
    logger.info("    Typosquats    : %d", len(typosquats))
    logger.info("    Curated       : %d", len(CURATED_BENIGN_URLS) + len(CURATED_PHISHING_URLS))
    logger.info("-" * 60)
    logger.info("  Output file     : %s", output)
    logger.info("=" * 60)


if __name__ == "__main__":
    ingest()