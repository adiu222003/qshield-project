"""
Q-Shield — Model Evaluation Script

Computes accuracy, precision, recall, F1, ROC-AUC, and generates
a confusion-matrix plot and ROC curve.

Usage:
    python -m scripts.evaluate
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qshield.config import DATASET_PATH, MODEL_PATH, RANDOM_STATE, TEST_SIZE
from qshield.features import extract_features, feature_names
from qshield.model import StackedEnsemble
from qshield.utils import get_logger

logger = get_logger("evaluate")

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"


def main() -> None:
    # ── Load ─────────────────────────────────────────────────
    df = pd.read_csv(DATASET_PATH)
    logger.info("Loaded %d samples", len(df))

    names = feature_names()
    rows, labels = [], []
    for _, r in df.iterrows():
        try:
            feats = extract_features(str(r["url"]).strip(), include_whois=False)
            rows.append([feats[n] for n in names])
            labels.append(int(r["label"]))
        except Exception:
            continue

    X = np.array(rows, dtype=np.float64)
    y = np.array(labels, dtype=np.int32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
    )

    # ── Train fresh or load existing ─────────────────────────
    if MODEL_PATH.exists():
        model = StackedEnsemble.load(MODEL_PATH)
        logger.info("Loaded existing model for evaluation")
    else:
        model = StackedEnsemble()
        model.fit(X_train, y_train)
        model.save()
        logger.info("Trained new model for evaluation")

    # ── Predict ──────────────────────────────────────────────
    y_proba = model.predict_proba(X_test)
    y_pred = (y_proba >= 0.5).astype(int)

    # ── Metrics ──────────────────────────────────────────────
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_test, y_proba)
    except ValueError:
        auc = 0.0

    print("\n" + "=" * 50)
    print("Q-Shield Model Evaluation")
    print("=" * 50)
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print("=" * 50)
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["Benign", "Phishing"]))

    # ── Plots ────────────────────────────────────────────────
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["Benign", "Phishing"]).plot(ax=ax, cmap="Blues")
    ax.set_title("Q-Shield — Confusion Matrix")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ROC Curve
    if auc > 0:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, color="#4361ee", lw=2, label=f"AUC = {auc:.3f}")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Q-Shield — ROC Curve")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(REPORT_DIR / "roc_curve.png", dpi=150)
        plt.close(fig)

    logger.info("Evaluation complete — reports saved to %s", REPORT_DIR)


if __name__ == "__main__":
    main()
