"""Minimal unit tests so the CI `pytest` step does something real."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import load_data
from preprocess import validate, preprocess


def test_data_loads():
    df, src = load_data()
    assert len(df) > 100
    assert "isFraud" in df.columns
    assert src in ("ieee_cis", "synthetic")


def test_validation_passes():
    df, _ = load_data()
    rep = validate(df)
    assert rep["target_present"] is True
    assert 0 <= rep["fraud_rate"] <= 1


def test_preprocess_shapes():
    df, _ = load_data()
    X, y, feats = preprocess(df)
    assert X.shape[0] == len(y)
    assert X.shape[1] == len(feats)
    assert X.dtype.name == "float32"


def test_fraud_rate_imbalanced():
    # Sanity: fraud class should be a minority (< 15%)
    df, _ = load_data()
    assert df["isFraud"].mean() < 0.15
