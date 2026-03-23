"""Evaluation utilities for fraud detection models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve


def evaluate_logistic_regression(model, X_test, y_test, threshold: float = 0.5) -> dict[str, Any]:
    """Evaluate logistic regression with classification metrics."""
    y_score = model.predict_proba(X_test)[:, 1]
    y_pred = (y_score >= threshold).astype(int)

    return {
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_score),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_score": y_score,
        "threshold": threshold,
    }


def evaluate_isolation_forest(model, X_test, y_test, threshold: float = 0.5) -> dict[str, Any]:
    """Evaluate isolation forest by mapping anomaly outputs to fraud labels."""
    y_score = -model.score_samples(X_test)  # Higher score means more anomalous
    y_pred = (y_score >= threshold).astype(int)

    return {
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_score),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_score": y_score,
        "threshold": threshold,
    }


def plot_roc_curves(y_true, scores: dict[str, np.ndarray], output_path: str) -> str:
    """Plot ROC curves for all models and save figure."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))

    for model_name, model_scores in scores.items():
        fpr, tpr, _ = roc_curve(y_true, model_scores)
        auc_value = roc_auc_score(y_true, model_scores)
        plt.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC={auc_value:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title("ROC Curve - Fraud Detection Models")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=120)
    plt.close()

    return str(output)


def evaluate_models(
    models: dict[str, Any],
    data_bundle: dict[str, Any],
    thresholds: dict[str, float] | None = None,
    roc_output_path: str = "reports/roc_curve.png",
) -> dict[str, Any]:
    """Run complete evaluation for all trained models."""
    X_test = data_bundle["X_test"]
    y_test = data_bundle["y_test"]

    thresholds = thresholds or {}
    logistic_threshold = float(thresholds.get("logistic_threshold", 0.5))
    isolation_threshold = float(thresholds.get("isolation_threshold", 0.5))

    log_metrics = evaluate_logistic_regression(models["logistic_regression"], X_test, y_test, threshold=logistic_threshold)
    iso_metrics = evaluate_isolation_forest(models["isolation_forest"], X_test, y_test, threshold=isolation_threshold)

    roc_path = plot_roc_curves(
        y_test,
        {
            "Logistic Regression": log_metrics["y_score"],
            "Isolation Forest": iso_metrics["y_score"],
        },
        output_path=roc_output_path,
    )

    return {
        "logistic_regression": {
            "f1_score": log_metrics["f1_score"],
            "roc_auc": log_metrics["roc_auc"],
            "confusion_matrix": log_metrics["confusion_matrix"],
            "threshold": log_metrics["threshold"],
        },
        "isolation_forest": {
            "f1_score": iso_metrics["f1_score"],
            "roc_auc": iso_metrics["roc_auc"],
            "confusion_matrix": iso_metrics["confusion_matrix"],
            "threshold": iso_metrics["threshold"],
        },
        "roc_curve_path": roc_path,
    }
