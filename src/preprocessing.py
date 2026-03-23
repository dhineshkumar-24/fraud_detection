"""Data loading and preprocessing utilities for fraud detection."""

from __future__ import annotations

from typing import Any

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _build_one_hot_encoder() -> OneHotEncoder:
    """Build an encoder compatible across scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def preprocess_data(
    df: pd.DataFrame,
    target_column: str = "is_fraud",
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Split, encode, scale, and rebalance the training data with SMOTE.

    Split strategy:
    - train/validation/test from original data
    - fit preprocessor on train only
    - apply SMOTE on transformed train only
    """
    feature_columns = [col for col in df.columns if col != target_column]
    X = df[feature_columns]
    y = df[target_column].astype(int)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_size,
        random_state=random_state,
        stratify=y_train_full,
    )

    categorical_features = ["location", "device_type"]
    numerical_features = ["transaction_amount", "transaction_time"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline([("onehot", _build_one_hot_encoder())]),
                categorical_features,
            ),
            ("numerical", Pipeline([("scaler", StandardScaler())]), numerical_features),
        ]
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    smote = SMOTE(random_state=random_state)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_processed, y_train)

    return {
        "X_train": X_train_processed,
        "X_val": X_val_processed,
        "X_test": X_test_processed,
        "y_train": y_train.to_numpy(),
        "y_val": y_val.to_numpy(),
        "y_test": y_test.to_numpy(),
        "X_train_resampled": X_train_resampled,
        "y_train_resampled": y_train_resampled,
        "preprocessor": preprocessor,
    }
