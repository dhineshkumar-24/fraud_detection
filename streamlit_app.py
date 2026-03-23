"""Simple Streamlit UI for fraud detection."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from data.generate_data import generate_synthetic_transactions
from src.predict import predict_transaction
from src.train import train_models


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "transactions.csv"
MODELS_DIR = PROJECT_ROOT / "models"

LOCATIONS = ["New York", "London", "Mumbai", "Berlin", "Tokyo"]
DEVICE_TYPES = ["mobile", "desktop", "tablet"]


def ensure_artifacts() -> None:
    """Generate data and train models if required artifacts are missing."""
    if not DATA_PATH.exists():
        generate_synthetic_transactions(output_path=str(DATA_PATH), n_samples=5000, fraud_ratio=0.05)

    required_files = [
        MODELS_DIR / "logistic_regression.joblib",
        MODELS_DIR / "isolation_forest.joblib",
        MODELS_DIR / "preprocessor.joblib",
    ]
    if not all(path.exists() for path in required_files):
        train_models(str(DATA_PATH), models_dir=str(MODELS_DIR))


def render_result(label: int, probability: float) -> None:
    """Show a clean prediction message based on logistic output."""
    if label == 1:
        st.error("Prediction: FRAUDULENT transaction")
    else:
        st.success("Prediction: NORMAL transaction")

    st.write(f"Fraud probability (Logistic Regression): **{probability:.2%}**")


def main() -> None:
    st.set_page_config(page_title="Fraud Detection", page_icon="💳", layout="centered")

    st.title("Fraud Detection System")
    st.caption("Enter transaction details and get instant fraud prediction.")

    with st.form("transaction_form"):
        transaction_amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            max_value=100000.0,
            value=120.0,
            step=1.0,
        )
        transaction_time = st.slider("Transaction Time (Hour)", min_value=0, max_value=23, value=12)
        location = st.selectbox("Location", options=LOCATIONS)
        device_type = st.selectbox("Device Type", options=DEVICE_TYPES)
        submit = st.form_submit_button("Predict")

    if submit:
        with st.spinner("Preparing model and generating prediction..."):
            ensure_artifacts()
            output = predict_transaction(
                transaction_amount=float(transaction_amount),
                transaction_time=int(transaction_time),
                location=location,
                device_type=device_type,
                models_dir=str(MODELS_DIR),
            )

        render_result(output["logistic_label"], output["logistic_probability"])

        st.subheader("Model Outputs")
        st.write(
            {
                "logistic_label": output["logistic_label"],
                "logistic_probability": round(output["logistic_probability"], 4),
                "isolation_label": output["isolation_label"],
                "isolation_anomaly_score": round(output["isolation_anomaly_score"], 4),
            }
        )


if __name__ == "__main__":
    main()
