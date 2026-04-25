"""
Data loader for IEEE-CIS Fraud Detection dataset.

- If IEEE-CIS CSVs are found at DATA_DIR, uses them.
- Otherwise, generates a small synthetic fraud-like dataset so the pipeline
  can run end-to-end without the real file. Replace DATA_DIR with your local
  path after downloading from:
  https://www.kaggle.com/competitions/ieee-fraud-detection/data
"""
import os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

DATA_DIR = os.environ.get("IEEE_CIS_DIR", "./data")


def _load_ieee_cis():
    """Load real IEEE-CIS if present. Merges transaction + identity on TransactionID."""
    trans_path = os.path.join(DATA_DIR, "train_transaction.csv")
    ident_path = os.path.join(DATA_DIR, "train_identity.csv")
    if not os.path.exists(trans_path):
        return None
    trans = pd.read_csv(trans_path)
    if os.path.exists(ident_path):
        ident = pd.read_csv(ident_path)
        df = trans.merge(ident, on="TransactionID", how="left")
    else:
        df = trans
    # Downsample to keep things manageable on a laptop
    if len(df) > 50000:
        df = df.sample(50000, random_state=42).reset_index(drop=True)
    return df


def _synthetic_fraud(n=5000, random_state=42):
    """Create a synthetic imbalanced dataset that mimics fraud structure."""
    X, y = make_classification(
        n_samples=n,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        weights=[0.97, 0.03],   # ~3% fraud, like IEEE-CIS
        flip_y=0.01,
        random_state=random_state,
    )
    cols = [f"V{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    # Add a high-cardinality categorical + a transaction amount column
    rng = np.random.default_rng(random_state)
    df["card_id"] = rng.integers(0, 500, size=n).astype(str)
    df["TransactionAmt"] = np.abs(rng.normal(100, 80, size=n))
    df["TransactionDT"] = np.arange(n)   # pseudo time column for drift sim
    df["isFraud"] = y
    return df


def load_data():
    """Return (dataframe, source_name)."""
    df = _load_ieee_cis()
    if df is not None:
        return df, "ieee_cis"
    return _synthetic_fraud(), "synthetic"


if __name__ == "__main__":
    df, src = load_data()
    print(f"Loaded {src}: shape={df.shape}, fraud_rate={df['isFraud'].mean():.4f}")
