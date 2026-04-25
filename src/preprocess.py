"""
Data validation, preprocessing, and feature engineering.
Covers Task 2: missing values, high-cardinality encoding, feature engineering.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def validate(df):
    """Basic schema / sanity checks. Returns a report dict."""
    report = {
        "rows": len(df),
        "cols": df.shape[1],
        "missing_pct": float(df.isna().mean().mean() * 100),
        "target_present": "isFraud" in df.columns,
        "fraud_rate": float(df["isFraud"].mean()) if "isFraud" in df.columns else None,
    }
    assert report["target_present"], "Target column 'isFraud' missing"
    return report


def preprocess(df, max_cat_cardinality=50):
    """
    Missing value handling + high-cardinality categorical handling + scaling.

    Strategy:
    - Numeric NaNs -> median.
    - Categorical NaNs -> 'missing' token.
    - High-cardinality (> max_cat_cardinality) -> frequency encoding.
    - Low-cardinality -> one-hot.
    - Drop ID-like columns we don't want the model to memorize.
    """
    df = df.copy()

    # Drop columns that are pure IDs / leakage risks
    for col in ["TransactionID", "TransactionDT"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    y = df["isFraud"].astype(int).values
    X = df.drop(columns=["isFraud"])

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # Numeric: median impute
    for c in num_cols:
        X[c] = X[c].fillna(X[c].median())

    # Categorical: fill + encode
    for c in cat_cols:
        X[c] = X[c].fillna("missing").astype(str)
        if X[c].nunique() > max_cat_cardinality:
            # High cardinality -> frequency encoding
            freq = X[c].value_counts(normalize=True)
            X[c] = X[c].map(freq).astype(float)
            num_cols.append(c)
        # low cardinality handled by get_dummies below

    # Catch any remaining non-numeric columns (real IEEE-CIS has many)
    remaining_cat = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if remaining_cat:
        # If still high-cardinality, frequency-encode; else one-hot
        for c in list(remaining_cat):
            if X[c].nunique() > max_cat_cardinality:
                freq = X[c].value_counts(normalize=True)
                X[c] = X[c].map(freq).astype(float)
                remaining_cat.remove(c)
        if remaining_cat:
            X = pd.get_dummies(X, columns=remaining_cat, drop_first=True)


    # Feature engineering: log-amount if present
    if "TransactionAmt" in X.columns:
        X["TransactionAmt_log"] = np.log1p(X["TransactionAmt"])

    # Scale numeric
    num_cols_final = X.select_dtypes(include=[np.number]).columns.tolist()
    scaler = StandardScaler()
    X[num_cols_final] = scaler.fit_transform(X[num_cols_final])

    return X.values.astype(np.float32), y, list(X.columns)
