"""Model definitions for fraud detection."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve


def train_logistic_regression(X_train, y_train, random_state: int = 42) -> LogisticRegression:
    """Train a baseline supervised classifier."""
    model = LogisticRegression(max_iter=2000, C=1.5, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def train_isolation_forest(
    X_train,
    y_train: np.ndarray | None = None,
    contamination: float = 0.05,
    random_state: int = 42,
) -> IsolationForest:
    """Train an unsupervised anomaly detector.

    If labels are provided, fit only on normal samples for cleaner anomaly boundaries.
    """
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
    )

    if y_train is not None:
        normal_mask = y_train == 0
        X_reference = X_train[normal_mask]
    else:
        X_reference = X_train

    model.fit(X_reference)
    return model


def find_best_threshold(y_true: np.ndarray, y_score: np.ndarray, default_threshold: float = 0.5) -> float:
    """Find threshold that maximizes F1-score on validation data."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)

    if thresholds.size == 0:
        return default_threshold

    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
    best_idx = int(np.nanargmax(f1_scores))
    return float(thresholds[best_idx])
