"""
Model training for fraud detection.
Covers:
  Task 2: imbalance handling (SMOTE vs class_weight) - compared
  Task 3: XGBoost, LightGBM, hybrid (RF + SelectKBest)
  Task 4: cost-sensitive learning (penalize false negatives more)
  Task 9: SHAP explainability
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, precision_recall_curve,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE

from data_loader import load_data
from preprocess import validate, preprocess


PLOT_DIR = "./plots"
MODEL_DIR = "./models"
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def evaluate(y_true, y_pred, y_prob, label):
    """Return dict of metrics and save confusion matrix plot."""
    metrics = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc":   float(roc_auc_score(y_true, y_prob)),
    }
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {label}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legit", "Fraud"]); ax.set_yticklabels(["Legit", "Fraud"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"cm_{label}.png"), dpi=110)
    plt.close(fig)
    return metrics


def train_xgboost(X_tr, y_tr, cost_sensitive=False):
    """XGBoost. scale_pos_weight handles imbalance / cost sensitivity."""
    pos = (y_tr == 1).sum()
    neg = (y_tr == 0).sum()
    spw = neg / max(pos, 1)
    if cost_sensitive:
        spw *= 3   # extra penalty on false negatives
    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        scale_pos_weight=spw, eval_metric="auc",
        tree_method="hist", random_state=42, n_jobs=-1,
    )
    model.fit(X_tr, y_tr)
    return model


def train_lightgbm(X_tr, y_tr):
    """LightGBM with class weighting."""
    model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=-1, learning_rate=0.1,
        class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
    )
    model.fit(X_tr, y_tr)
    return model


def train_hybrid_rf(X_tr, y_tr):
    """Hybrid: feature selection (SelectKBest) + Random Forest."""
    k = min(20, X_tr.shape[1])
    pipe = Pipeline([
        ("fs", SelectKBest(f_classif, k=k)),
        ("rf", RandomForestClassifier(
            n_estimators=200, max_depth=12,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )),
    ])
    pipe.fit(X_tr, y_tr)
    return pipe


def run_imbalance_comparison(X_tr, y_tr, X_te, y_te):
    """Task 2: compare SMOTE vs class weighting."""
    results = {}

    # Strategy 1: SMOTE + XGBoost (no scale_pos_weight)
    sm = SMOTE(random_state=42)
    X_sm, y_sm = sm.fit_resample(X_tr, y_tr)
    m1 = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        eval_metric="auc", tree_method="hist", random_state=42, n_jobs=-1,
    )
    m1.fit(X_sm, y_sm)
    p1 = m1.predict_proba(X_te)[:, 1]
    results["SMOTE_xgb"] = evaluate(y_te, (p1 > 0.5).astype(int), p1, "smote_xgb")

    # Strategy 2: class weight via scale_pos_weight
    m2 = train_xgboost(X_tr, y_tr, cost_sensitive=False)
    p2 = m2.predict_proba(X_te)[:, 1]
    results["ClassWeight_xgb"] = evaluate(y_te, (p2 > 0.5).astype(int), p2, "cw_xgb")

    return results


def cost_analysis(y_true, y_pred, fraud_avg_loss=500, false_alarm_cost=5):
    """Task 4: translate confusion matrix into dollar-ish business impact."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fraud_loss = fn * fraud_avg_loss        # fraud we missed
    ops_cost  = fp * false_alarm_cost       # false alarms to review
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "missed_fraud_loss": fraud_loss, "false_alarm_cost": ops_cost,
            "total_cost": fraud_loss + ops_cost}


def shap_analysis(model, X_te, feature_names, label):
    """Task 9: SHAP feature importance. Falls back to built-in importance on failure."""
    try:
        import shap
        # TreeExplainer works for XGB / LGB / RF
        explainer = shap.TreeExplainer(model)
        # Use a small sample for speed
        sample = X_te[:200]
        sv = explainer.shap_values(sample)
        if isinstance(sv, list):   # some versions return list per class
            sv = sv[1] if len(sv) > 1 else sv[0]
        mean_abs = np.abs(sv).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:15]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh([feature_names[i] for i in order][::-1],
                mean_abs[order][::-1], color="#4a7ab8")
        ax.set_title(f"SHAP Feature Importance — {label}")
        ax.set_xlabel("mean(|SHAP value|)")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, f"shap_{label}.png"), dpi=110)
        plt.close(fig)
        return {feature_names[i]: float(mean_abs[i]) for i in order}
    except Exception as e:
        print(f"[SHAP fallback] {e}")
        if hasattr(model, "feature_importances_"):
            imps = model.feature_importances_
            order = np.argsort(imps)[::-1][:15]
            return {feature_names[i]: float(imps[i]) for i in order}
        return {}


def main():
    print("=" * 60)
    print("FRAUD DETECTION — TRAINING PIPELINE")
    print("=" * 60)

    df, src = load_data()
    print(f"Data source: {src} | shape={df.shape}")
    print("Validation:", validate(df))

    X, y, feat_names = preprocess(df)
    print(f"After preprocess: X={X.shape}, fraud_rate={y.mean():.4f}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)

    all_results = {}

    # ---- Task 2: imbalance strategy comparison ----
    print("\n[Task 2] Imbalance strategy comparison...")
    all_results["imbalance_comparison"] = run_imbalance_comparison(
        X_tr, y_tr, X_te, y_te)
    for k, v in all_results["imbalance_comparison"].items():
        print(f"  {k}: {v}")

    # ---- Task 3: three models ----
    print("\n[Task 3] Training XGBoost / LightGBM / Hybrid RF+FS...")
    models = {
        "xgboost":    train_xgboost(X_tr, y_tr),
        "lightgbm":   train_lightgbm(X_tr, y_tr),
        "hybrid_rf":  train_hybrid_rf(X_tr, y_tr),
    }
    model_metrics = {}
    for name, m in models.items():
        prob = m.predict_proba(X_te)[:, 1]
        pred = (prob > 0.5).astype(int)
        model_metrics[name] = evaluate(y_te, pred, prob, name)
        joblib.dump(m, os.path.join(MODEL_DIR, f"{name}.joblib"))
        print(f"  {name}: {model_metrics[name]}")
    all_results["models"] = model_metrics

    # ---- Task 4: cost-sensitive training ----
    print("\n[Task 4] Cost-sensitive training...")
    m_cost = train_xgboost(X_tr, y_tr, cost_sensitive=True)
    p = m_cost.predict_proba(X_te)[:, 1]
    pred = (p > 0.5).astype(int)
    all_results["cost_sensitive"] = {
        "metrics": evaluate(y_te, pred, p, "cost_sensitive"),
        "business_standard": cost_analysis(
            y_te, (models["xgboost"].predict_proba(X_te)[:, 1] > 0.5).astype(int)),
        "business_cost_sens": cost_analysis(y_te, pred),
    }
    print(f"  Standard cost impact: {all_results['cost_sensitive']['business_standard']}")
    print(f"  Cost-sensitive impact: {all_results['cost_sensitive']['business_cost_sens']}")
    joblib.dump(m_cost, os.path.join(MODEL_DIR, "xgb_cost_sensitive.joblib"))

    # ---- Task 9: SHAP explainability ----
    print("\n[Task 9] SHAP analysis on best model (XGBoost)...")
    all_results["shap_top_features"] = shap_analysis(
        models["xgboost"], X_te, feat_names, "xgboost")
    print(f"  Top features: {list(all_results['shap_top_features'].keys())[:5]}")

    # Save metrics JSON (Task 5 will use these as CI artifact)
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved metrics to {MODEL_DIR}/metrics.json")
    print("Done.")


if __name__ == "__main__":
    main()
