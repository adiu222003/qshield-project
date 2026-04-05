"""
Q-Shield — Model Training Script

Loads the dataset, extracts lexical features, trains the stacked
ensemble model, and saves it to models/qshield_model.joblib.

Usage:
    python -m scripts.train
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qshield.config import DATASET_PATH, MODEL_PATH
from qshield.features import extract_features, feature_names
from qshield.model import StackedEnsemble
from qshield.utils import get_logger

logger = get_logger("train")


def main() -> None:
    # ── Load dataset ─────────────────────────────────────────
    if not DATASET_PATH.exists():
        logger.error("Dataset not found at %s. Run: python -m scripts.ingest_dataset", DATASET_PATH)
        sys.exit(1)

    df = pd.read_csv(DATASET_PATH)
    logger.info("Loaded %d samples from %s", len(df), DATASET_PATH)

    if len(df) < 20:
        logger.error("Dataset too small for training. Need ≥20 samples.")
        sys.exit(1)

    # ── Extract features ─────────────────────────────────────
    logger.info("Extracting features …")
    names = feature_names()
    feature_rows = []
    labels = []
    skipped = 0

    for _, row in df.iterrows():
        url = str(row["url"]).strip()
        label = int(row["label"])
        try:
            feats = extract_features(url, include_whois=False)
            feature_rows.append([feats[n] for n in names])
            labels.append(label)
        except Exception as exc:
            logger.warning("Skipping %s: %s", url[:60], exc)
            skipped += 1

    X = np.array(feature_rows, dtype=np.float64)
    y = np.array(labels, dtype=np.int32)
    logger.info(
        "Feature matrix: %s (skipped %d rows)", X.shape, skipped,
    )

    # ── Train ────────────────────────────────────────────────
    model = StackedEnsemble()
    model.fit(X, y, cv=min(5, len(y) // 2))

    # ── Save ─────────────────────────────────────────────────
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    logger.info("Training complete — model saved to %s", MODEL_PATH)

    # Quick sanity check
    proba = model.predict_proba(X[:5])
    logger.info("Sanity-check probabilities (first 5): %s", proba.round(3))


if __name__ == "__main__":
    main()
