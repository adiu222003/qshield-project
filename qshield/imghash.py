"""
Q-Shield — Image Hash Blacklist

Computes MD5 and perceptual hashes (pHash) for uploaded images
and checks them against a local database of known-malicious
QR code images.

If a match is found the pipeline can short-circuit to DANGEROUS.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image
import imagehash
import io

from qshield.config import HASH_DB_PATH
from qshield.utils import get_logger

logger = get_logger("imghash")

# pHash Hamming-distance threshold (≤ this value = match)
PHASH_THRESHOLD = 8


# ── Hash computation ─────────────────────────────────────────

def compute_md5(raw_bytes: bytes) -> str:
    """Return the hex MD5 digest of raw image bytes."""
    return hashlib.md5(raw_bytes).hexdigest()


def compute_phash(image: np.ndarray) -> str:
    """Compute the perceptual hash (pHash) of an OpenCV image."""
    pil_img = Image.fromarray(
        image if len(image.shape) == 2
        else image[:, :, ::-1]  # BGR → RGB
    )
    return str(imagehash.phash(pil_img))


# ── Database I/O ─────────────────────────────────────────────

def _load_db(path: Path = HASH_DB_PATH) -> Dict:
    """Load the malicious-hash JSON database."""
    if not path.exists():
        return {"md5": {}, "phash": []}
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    # Ensure expected keys exist
    if "md5" not in data:
        data["md5"] = {}
    if "phash" not in data:
        data["phash"] = []
    return data


def _save_db(data: Dict, path: Path = HASH_DB_PATH) -> None:
    """Persist the malicious-hash database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def register_malicious(
    raw_bytes: bytes,
    image: np.ndarray,
    label: str = "unknown",
) -> None:
    """Add an image's hashes to the blacklist database."""
    md5 = compute_md5(raw_bytes)
    phash = compute_phash(image)
    db = _load_db()
    db["md5"][md5] = label
    db["phash"].append({"hash": phash, "label": label})
    _save_db(db)
    logger.info("Registered malicious hash — MD5=%s  pHash=%s", md5, phash)


# ── Lookup ───────────────────────────────────────────────────

def check_hash(
    raw_bytes: bytes,
    image: np.ndarray,
) -> Tuple[bool, float, Optional[str]]:
    """
    Check image against the blacklist.

    Returns
    -------
    (is_match, confidence, label)
        * is_match  — True if a blacklist entry matched.
        * confidence — 0.0-1.0 (1.0 = exact MD5 match).
        * label     — human-readable label from the DB, or None.
    """
    db = _load_db()
    md5 = compute_md5(raw_bytes)

    # Exact MD5 match → highest confidence
    if md5 in db.get("md5", {}):
        label = db["md5"][md5]
        logger.warning("MD5 blacklist hit: %s → %s", md5, label)
        return True, 1.0, label

    # Perceptual hash fuzzy match
    phash = compute_phash(image)
    current = imagehash.hex_to_hash(phash)
    for entry in db.get("phash", []):
        stored = imagehash.hex_to_hash(entry["hash"])
        distance = current - stored
        if distance <= PHASH_THRESHOLD:
            confidence = 1.0 - (distance / (PHASH_THRESHOLD * 2))
            logger.warning(
                "pHash blacklist hit (distance=%d): %s → %s",
                distance, phash, entry["label"],
            )
            return True, confidence, entry["label"]

    logger.info("No blacklist match (MD5=%s, pHash=%s)", md5, phash)
    return False, 0.0, None
