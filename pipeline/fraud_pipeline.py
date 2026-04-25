"""
Kubeflow Pipeline (KFP v2) for fraud detection.
Covers Task 1: ingestion, validation, preprocessing, feature engineering,
training, evaluation, conditional deployment, retries.

To compile: python fraud_pipeline.py   -> produces fraud_pipeline.yaml
Upload the YAML via Kubeflow UI to run.
"""
from kfp import dsl
from kfp import compiler


@dsl.component(
    base_image="python:3.10",
    packages_to_install=["pandas", "numpy", "scikit-learn"],
)
def ingest_op(data_path: str, out_csv: dsl.OutputPath("Dataset")) -> None:
    """Task: Data Ingestion. Loads CSV or generates synthetic fallback."""
    import os, pandas as pd, numpy as np
    from sklearn.datasets import make_classification
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        X, y = make_classification(n_samples=5000, n_features=20,
                                   weights=[0.97, 0.03], random_state=42)
        df = pd.DataFrame(X, columns=[f"V{i}" for i in range(20)])
        df["isFraud"] = y
    df.to_csv(out_csv, index=False)


@dsl.component(base_image="python:3.10", packages_to_install=["pandas"])
def validate_op(in_csv: dsl.InputPath("Dataset")) -> dict:
    """Task: Data Validation. Returns schema/quality report."""
    import pandas as pd
    df = pd.read_csv(in_csv)
    assert "isFraud" in df.columns, "Target missing"
    return {
        "rows": len(df),
        "cols": int(df.shape[1]),
        "missing_pct": float(df.isna().mean().mean() * 100),
        "fraud_rate": float(df["isFraud"].mean()),
    }


@dsl.component(
    base_image="python:3.10",
    packages_to_install=["pandas", "numpy", "scikit-learn"],
)
def preprocess_op(in_csv: dsl.InputPath("Dataset"),
                  out_npz: dsl.OutputPath("Dataset")) -> None:
    """Task: Preprocessing + Feature Engineering."""
    import pandas as pd, numpy as np
    from sklearn.preprocessing import StandardScaler
    df = pd.read_csv(in_csv)
    y = df["isFraud"].astype(int).values
    X = df.drop(columns=["isFraud"])
    for c in X.select_dtypes(include=[np.number]).columns:
        X[c] = X[c].fillna(X[c].median())
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.select_dtypes(include=[np.number]))
    np.savez(out_npz, X=Xs.astype(np.float32), y=y)


@dsl.component(
    base_image="python:3.10",
    packages_to_install=["numpy", "scikit-learn", "xgboost", "joblib"],
)
def train_op(in_npz: dsl.InputPath("Dataset"),
             model_out: dsl.OutputPath("Model"),
             model_type: str = "xgboost") -> None:
    """Task: Training. Parameterized by model_type."""
    import numpy as np, joblib, xgboost as xgb
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    d = np.load(in_npz)
    X, y = d["X"], d["y"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)
    pos, neg = (y_tr == 1).sum(), (y_tr == 0).sum()
    if model_type == "xgboost":
        m = xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            scale_pos_weight=neg / max(pos, 1),
            eval_metric="auc", random_state=42)
    else:
        m = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42)
    m.fit(X_tr, y_tr)
    joblib.dump({"model": m, "X_te": X_te, "y_te": y_te}, model_out)


@dsl.component(
    base_image="python:3.10",
    packages_to_install=["numpy", "scikit-learn", "joblib"],
)
def evaluate_op(model_in: dsl.InputPath("Model")) -> float:
    """Task: Evaluation. Returns AUC (used by conditional deploy gate)."""
    import joblib
    from sklearn.metrics import (precision_score, recall_score,
                                 f1_score, roc_auc_score)
    bundle = joblib.load(model_in)
    m, X_te, y_te = bundle["model"], bundle["X_te"], bundle["y_te"]
    prob = m.predict_proba(X_te)[:, 1]
    pred = (prob > 0.5).astype(int)
    print({
        "precision": float(precision_score(y_te, pred, zero_division=0)),
        "recall":    float(recall_score(y_te, pred, zero_division=0)),
        "f1":        float(f1_score(y_te, pred, zero_division=0)),
        "auc_roc":   float(roc_auc_score(y_te, prob)),
    })
    return float(roc_auc_score(y_te, prob))


@dsl.component(base_image="python:3.10")
def deploy_op(auc: float) -> str:
    """Task: Conditional deployment. Only runs if AUC passes the gate."""
    print(f"Deploying model with AUC={auc:.3f}")
    # In real setup this would kubectl apply / create a KServe InferenceService.
    return f"deployed_auc_{auc:.3f}"


@dsl.pipeline(
    name="fraud-detection-pipeline",
    description="End-to-end fraud detection with conditional deploy + retries.",
)
def fraud_pipeline(data_path: str = "/data/train_transaction.csv",
                   model_type: str = "xgboost",
                   auc_threshold: float = 0.80):
    ingest = ingest_op(data_path=data_path)
    ingest.set_retry(num_retries=2)                           # retry on failure

    validation = validate_op(in_csv=ingest.outputs["out_csv"])
    validation.set_retry(num_retries=2)

    prep = preprocess_op(in_csv=ingest.outputs["out_csv"])
    prep.set_retry(num_retries=2)

    train = train_op(in_npz=prep.outputs["out_npz"], model_type=model_type)
    train.set_cpu_limit("2").set_memory_limit("4Gi")
    train.set_retry(num_retries=2)

    evalr = evaluate_op(model_in=train.outputs["model_out"])

    # Conditional deployment — only deploy if AUC crosses threshold
    with dsl.If(evalr.output >= auc_threshold, name="auc-gate"):
        deploy_op(auc=evalr.output)


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=fraud_pipeline,
        package_path="fraud_pipeline.yaml",
    )
    print("Compiled: fraud_pipeline.yaml (upload to Kubeflow UI)")
