"""Training pipeline for fraud detection models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.model import find_best_threshold, train_isolation_forest, train_logistic_regression
from src.preprocessing import preprocess_data


def train_models(data_path: str, models_dir: str = "models") -> dict[str, Any]:
    """Load data, preprocess features, train models, and save artifacts."""
    df = pd.read_csv(data_path)
    data_bundle = preprocess_data(df)

    logistic_model = train_logistic_regression(
        data_bundle["X_train_resampled"],
        data_bundle["y_train_resampled"],
    )
    isolation_model = train_isolation_forest(
        data_bundle["X_train"],
        data_bundle["y_train"],
        contamination=0.05,
    )

    X_val = data_bundle["X_val"]
    y_val = data_bundle["y_val"]

    logistic_val_scores = logistic_model.predict_proba(X_val)[:, 1]
    logistic_threshold = find_best_threshold(y_val, logistic_val_scores, default_threshold=0.5)

    isolation_val_scores = -isolation_model.score_samples(X_val)
    isolation_threshold = find_best_threshold(y_val, isolation_val_scores, default_threshold=0.5)

    model_dir = Path(models_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    logistic_path = model_dir / "logistic_regression.joblib"
    isolation_path = model_dir / "isolation_forest.joblib"
    preprocessor_path = model_dir / "preprocessor.joblib"
    thresholds_path = model_dir / "thresholds.joblib"

    joblib.dump(logistic_model, logistic_path)
    joblib.dump(isolation_model, isolation_path)
    joblib.dump(data_bundle["preprocessor"], preprocessor_path)
    joblib.dump(
        {
            "logistic_threshold": logistic_threshold,
            "isolation_threshold": isolation_threshold,
        },
        thresholds_path,
    )

    return {
        "models": {
            "logistic_regression": logistic_model,
            "isolation_forest": isolation_model,
        },
        "thresholds": {
            "logistic_threshold": logistic_threshold,
            "isolation_threshold": isolation_threshold,
        },
        "data": data_bundle,
        "paths": {
            "logistic_regression": str(logistic_path),
            "isolation_forest": str(isolation_path),
            "preprocessor": str(preprocessor_path),
            "thresholds": str(thresholds_path),
        },
    }
