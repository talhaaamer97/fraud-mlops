"""
Task 7: Time-based drift simulation.
Task 8: Retraining strategy comparison (threshold-based vs periodic vs hybrid).

Simulates streaming data in time windows. Injects drift in later windows by
shifting feature distributions and flipping some fraud patterns. Compares
three retraining strategies on recall + compute cost.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, roc_auc_score

from data_loader import load_data
from preprocess import preprocess

PLOT_DIR = "./plots"
os.makedirs(PLOT_DIR, exist_ok=True)

RECALL_THRESHOLD = 0.55   # retrain if recall drops below this
PERIODIC_EVERY  = 3       # retrain every N windows


def make_windows(X, y, n_windows=8, drift_from=4, rng=None):
    """Split data into time windows and inject drift starting at `drift_from`."""
    rng = rng or np.random.default_rng(0)
    idx = np.arange(len(y))
    rng.shuffle(idx)
    X, y = X[idx], y[idx]
    sizes = np.array_split(idx, n_windows)
    windows = []
    for wi, s in enumerate(sizes):
        Xi, yi = X[:len(s)].copy(), y[:len(s)].copy()
        if wi >= drift_from:
            # Inject drift: shift half the features + flip 5% of labels
            shift = (wi - drift_from + 1) * 0.4
            k = Xi.shape[1] // 2
            Xi[:, :k] = Xi[:, :k] + shift
            flip_mask = rng.random(len(yi)) < 0.05
            yi[flip_mask] = 1 - yi[flip_mask]
        windows.append((Xi, yi))
        X = X[len(s):]; y = y[len(s):]
    return windows


def fit_model(X, y):
    pos = (y == 1).sum(); neg = (y == 0).sum()
    spw = neg / max(pos, 1)
    m = xgb.XGBClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.1,
        scale_pos_weight=spw, eval_metric="auc",
        tree_method="hist", random_state=42, n_jobs=-1, verbosity=0,
    )
    m.fit(X, y)
    return m


def run_strategy(strategy, windows):
    """Run one retraining strategy across all windows. Return per-window metrics."""
    # Train initial model on window 0
    X0, y0 = windows[0]
    model = fit_model(X0, y0)
    history = {"recall": [], "auc": [], "retrained": [], "cumulative_retrains": 0}
    cumulative_data_X = [X0]
    cumulative_data_y = [y0]

    for wi in range(1, len(windows)):
        Xi, yi = windows[wi]
        prob = model.predict_proba(Xi)[:, 1]
        pred = (prob > 0.5).astype(int)
        rec  = recall_score(yi, pred, zero_division=0)
        auc  = roc_auc_score(yi, prob) if len(np.unique(yi)) > 1 else 0.5

        retrain = False
        if strategy == "threshold":
            retrain = rec < RECALL_THRESHOLD
        elif strategy == "periodic":
            retrain = (wi % PERIODIC_EVERY == 0)
        elif strategy == "hybrid":
            retrain = rec < RECALL_THRESHOLD or (wi % PERIODIC_EVERY == 0)
        elif strategy == "none":
            retrain = False

        if retrain:
            cumulative_data_X.append(Xi)
            cumulative_data_y.append(yi)
            X_all = np.vstack(cumulative_data_X)
            y_all = np.concatenate(cumulative_data_y)
            model = fit_model(X_all, y_all)
            history["cumulative_retrains"] += 1

        history["recall"].append(float(rec))
        history["auc"].append(float(auc))
        history["retrained"].append(bool(retrain))

    return history


def main():
    df, _ = load_data()
    X, y, _ = preprocess(df)
    # Hold out 25% as untouched validation; rest used for windowed stream
    X_stream, _, y_stream, _ = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)
    windows = make_windows(X_stream, y_stream, n_windows=8, drift_from=4)

    print("Window fraud rates:",
          [f"{y.mean():.3f}" for _, y in windows])

    results = {}
    for strat in ["none", "threshold", "periodic", "hybrid"]:
        results[strat] = run_strategy(strat, windows)
        print(f"{strat:10s} | retrains={results[strat]['cumulative_retrains']} | "
              f"avg_recall={np.mean(results[strat]['recall']):.3f}")

    # Plot recall over time per strategy
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = list(range(1, len(windows)))
    for strat, h in results.items():
        ax.plot(xs, h["recall"], marker="o", label=strat)
    ax.axvline(4, color="red", linestyle="--", alpha=0.5, label="drift starts")
    ax.axhline(RECALL_THRESHOLD, color="gray", linestyle=":", alpha=0.5,
               label=f"threshold ({RECALL_THRESHOLD})")
    ax.set_xlabel("Time window"); ax.set_ylabel("Recall")
    ax.set_title("Retraining Strategy Comparison under Drift")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "retraining_comparison.png"), dpi=110)
    plt.close(fig)

    # Cost/stability summary
    summary = {s: {
        "retrains": results[s]["cumulative_retrains"],
        "avg_recall": float(np.mean(results[s]["recall"])),
        "recall_stdev": float(np.std(results[s]["recall"])),
        "final_recall": float(results[s]["recall"][-1]),
    } for s in results}
    with open("./models/drift_retraining.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSummary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
