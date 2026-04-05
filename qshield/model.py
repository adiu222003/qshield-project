"""
Q-Shield — Stacked Ensemble ML Model

Architecture:
    Layer 1:  RandomForestClassifier  +  XGBClassifier
    Layer 2:  LogisticRegression meta-classifier
    Calibration: CalibratedClassifierCV (isotonic)

Provides train / predict / save / load functions.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_predict
from xgboost import XGBClassifier

from qshield.config import MODEL_PATH, RANDOM_STATE
from qshield.utils import get_logger

logger = get_logger("model")


class StackedEnsemble:
    """
    Two-layer stacked ensemble with isotonic calibration.

    Layer-1 base learners produce out-of-fold predictions that
    become features for the Layer-2 meta-learner.
    """

    def __init__(self):
        self.rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        self.xgb = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            use_label_encoder=False,
            eval_metric="logloss",
            verbosity=0,
        )
        self.meta = LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,
        )
        self.calibrator: Optional[CalibratedClassifierCV] = None
        self._fitted = False

    # ── Training ─────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> "StackedEnsemble":
        """
        Train the stacked ensemble.

        1. Generate cross-validated predictions from base learners.
        2. Stack predictions as features for meta-learner.
        3. Refit base learners on full data.
        4. Calibrate with isotonic regression.
        """
        logger.info("Training stacked ensemble on %d samples", len(y))

        # Out-of-fold predictions for meta features
        rf_oof = cross_val_predict(
            self.rf, X, y, cv=cv, method="predict_proba",
        )[:, 1]
        xgb_oof = cross_val_predict(
            self.xgb, X, y, cv=cv, method="predict_proba",
        )[:, 1]

        meta_features = np.column_stack([rf_oof, xgb_oof])
        self.meta.fit(meta_features, y)
        logger.info("Meta-classifier trained on stacked predictions")

        # Refit base learners on full training data
        self.rf.fit(X, y)
        self.xgb.fit(X, y)

        # Isotonic calibration
        self.calibrator = CalibratedClassifierCV(
            self.meta, method="isotonic", cv=cv,
        )
        self.calibrator.fit(meta_features, y)
        logger.info("Isotonic calibration complete")

        self._fitted = True
        return self

    # ── Prediction ───────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated probability of malicious class."""
        rf_pred = self.rf.predict_proba(X)[:, 1]
        xgb_pred = self.xgb.predict_proba(X)[:, 1]
        meta_features = np.column_stack([rf_pred, xgb_pred])
        if self.calibrator is not None:
            return self.calibrator.predict_proba(meta_features)[:, 1]
        return self.meta.predict_proba(meta_features)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions (0 = benign, 1 = malicious)."""
        proba = self.predict_proba(X)
        return (proba >= 0.5).astype(int)

    # ── Persistence ──────────────────────────────────────────

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "StackedEnsemble":
        model = joblib.load(path)
        logger.info("Model loaded from %s", path)
        return model

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def feature_importances(self) -> dict:
        """Return RandomForest feature importances (best proxy)."""
        if not self._fitted:
            return {}
        return dict(enumerate(self.rf.feature_importances_))


# ── Convenience functions ────────────────────────────────────

def load_model(path: Path = MODEL_PATH) -> Optional[StackedEnsemble]:
    """Load a trained model; return None if file missing."""
    if not path.exists():
        logger.warning("No trained model at %s", path)
        return None
    return StackedEnsemble.load(path)


def predict_url(model: StackedEnsemble, feature_vector: np.ndarray) -> Tuple[float, int]:
    """
    Predict malicious probability for a single feature vector.

    Returns (probability, label).
    """
    X = feature_vector.reshape(1, -1)
    proba = float(model.predict_proba(X)[0])
    label = int(proba >= 0.5)
    return proba, label
