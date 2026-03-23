"""Prediction utilities for single transaction scoring."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def load_artifacts(models_dir: str = "models"):
    """Load preprocessor and model artifacts from disk."""
    models_path = Path(models_dir)
    logistic_model = joblib.load(models_path / "logistic_regression.joblib")
    isolation_model = joblib.load(models_path / "isolation_forest.joblib")
    preprocessor = joblib.load(models_path / "preprocessor.joblib")

    thresholds_path = models_path / "thresholds.joblib"
    if thresholds_path.exists():
        thresholds = joblib.load(thresholds_path)
    else:
        thresholds = {"logistic_threshold": 0.5, "isolation_threshold": 0.5}

    return logistic_model, isolation_model, preprocessor, thresholds


def predict_transaction(
    transaction_amount: float,
    transaction_time: int,
    location: str,
    device_type: str,
    models_dir: str = "models",
) -> dict[str, float | int]:
    """Score a single transaction and return model outputs."""
    logistic_model, isolation_model, preprocessor, thresholds = load_artifacts(models_dir=models_dir)

    row = pd.DataFrame(
        [
            {
                "transaction_amount": transaction_amount,
                "transaction_time": transaction_time,
                "location": location,
                "device_type": device_type,
            }
        ]
    )

    X = preprocessor.transform(row)

    logistic_prob = float(logistic_model.predict_proba(X)[:, 1][0])
    logistic_label = int(logistic_prob >= float(thresholds.get("logistic_threshold", 0.5)))

    iso_anomaly_score = float(-isolation_model.score_samples(X)[0])
    iso_label = int(iso_anomaly_score >= float(thresholds.get("isolation_threshold", 0.5)))

    return {
        "logistic_label": logistic_label,
        "logistic_probability": logistic_prob,
        "isolation_label": iso_label,
        "isolation_anomaly_score": iso_anomaly_score,
    }
