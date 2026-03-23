"""Entrypoint for the fraud detection project."""

from __future__ import annotations

from pathlib import Path

from data.generate_data import generate_synthetic_transactions
from src.evaluate import evaluate_models
from src.train import train_models


def _print_metrics(evaluation_results: dict) -> None:
    """Print model metrics in a readable format."""
    for model_name in ["logistic_regression", "isolation_forest"]:
        metrics = evaluation_results[model_name]
        print(f"\n{model_name.replace('_', ' ').title()}")
        print("-" * 40)
        print(f"F1-score: {metrics['f1_score']:.4f}")
        print(f"ROC-AUC : {metrics['roc_auc']:.4f}")
        print(f"Threshold: {metrics['threshold']:.4f}")
        print("Confusion Matrix:")
        print(metrics["confusion_matrix"])


def main() -> None:
    """Run data generation, training, and evaluation in order."""
    project_root = Path(__file__).resolve().parent
    data_path = project_root / "transactions.csv"

    if not data_path.exists():
        print("No dataset found. Generating synthetic transactions.csv ...")
        generate_synthetic_transactions(output_path=str(data_path), n_samples=5000, fraud_ratio=0.05)
        print(f"Dataset created at: {data_path}")
    else:
        print(f"Using existing dataset: {data_path}")

    print("\nTraining models...")
    training_output = train_models(str(data_path), models_dir=str(project_root / "models"))

    print("Evaluating models...")
    evaluation_results = evaluate_models(
        training_output["models"],
        training_output["data"],
        thresholds=training_output["thresholds"],
        roc_output_path=str(project_root / "reports" / "roc_curve.png"),
    )

    print("\nModel Performance")
    print("=" * 40)
    _print_metrics(evaluation_results)
    print(f"\nROC curve saved to: {evaluation_results['roc_curve_path']}")


if __name__ == "__main__":
    main()
