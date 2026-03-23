"""Generate a synthetic transaction dataset for fraud detection."""

from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_transactions(
    output_path: str = "transactions.csv",
    n_samples: int = 5000,
    fraud_ratio: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate and save synthetic transactions with class imbalance."""
    rng = np.random.default_rng(random_state)

    fraud_count = int(n_samples * fraud_ratio)
    normal_count = n_samples - fraud_count

    locations = ["New York", "London", "Mumbai", "Berlin", "Tokyo"]
    device_types = ["mobile", "desktop", "tablet"]

    normal_df = pd.DataFrame(
        {
            "transaction_amount": np.round(rng.normal(80, 35, normal_count).clip(1, 2000), 2),
            "transaction_time": rng.integers(6, 23, normal_count),
            "location": rng.choice(locations, normal_count, p=[0.28, 0.23, 0.2, 0.15, 0.14]),
            "device_type": rng.choice(device_types, normal_count, p=[0.55, 0.35, 0.1]),
            "is_fraud": 0,
        }
    )

    fraud_df = pd.DataFrame(
        {
            "transaction_amount": np.round(rng.normal(320, 220, fraud_count).clip(5, 5000), 2),
            "transaction_time": rng.integers(0, 24, fraud_count),
            "location": rng.choice(locations, fraud_count, p=[0.1, 0.2, 0.45, 0.15, 0.1]),
            "device_type": rng.choice(device_types, fraud_count, p=[0.75, 0.15, 0.1]),
            "is_fraud": 1,
        }
    )

    # Make fraud transactions more likely during late-night hours.
    late_night_mask = rng.random(fraud_count) < 0.55
    fraud_df.loc[late_night_mask, "transaction_time"] = rng.choice([0, 1, 2, 3, 4, 5, 23], late_night_mask.sum())

    df = pd.concat([normal_df, fraud_df], ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    return df


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    dataset_path = root / "transactions.csv"
    generated = generate_synthetic_transactions(output_path=str(dataset_path))
    print(f"Dataset created at: {dataset_path}")
    print(f"Shape: {generated.shape}")
    print(generated["is_fraud"].value_counts(normalize=True).rename("ratio"))
