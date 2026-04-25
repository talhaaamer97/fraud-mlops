"""
Generates PNG 'screenshots' that mimic the Grafana dashboards described in
fraud_dashboard.json. Used for the report since we can't run a live Grafana
in this environment. The numbers are synthetic but realistic-looking.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "./plots"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(7)

# ─── System Health panel ───
t = np.arange(360)     # last 6h at 1-min resolution
req_rate = 50 + 15 * np.sin(t / 30) + rng.normal(0, 3, len(t))
latency  = 0.08 + 0.02 * np.sin(t / 40) + rng.normal(0, 0.005, len(t))
latency[250:260] = 0.45  # a spike
errors   = np.clip(rng.normal(0.8, 0.3, len(t)), 0, None)
errors[250:260] += 3     # error spike during latency spike
cpu_pct  = 25 + 10 * np.sin(t / 50) + rng.normal(0, 2, len(t))

fig, axes = plt.subplots(2, 2, figsize=(12, 7))
fig.suptitle("Dashboard 1 — System Health", fontsize=13, fontweight="bold")

axes[0, 0].plot(t, req_rate, color="#4a7ab8")
axes[0, 0].set_title("API Request Rate (req/s)"); axes[0, 0].grid(alpha=0.3)

axes[0, 1].plot(t, latency, color="#d9534f")
axes[0, 1].set_title("API p95 Latency (s)"); axes[0, 1].grid(alpha=0.3)
axes[0, 1].axhline(0.5, ls="--", color="red", alpha=0.5, label="alert threshold")
axes[0, 1].legend()

axes[1, 0].plot(t, errors, color="#f0ad4e")
axes[1, 0].set_title("Error Rate (%)"); axes[1, 0].grid(alpha=0.3)

axes[1, 1].plot(t, cpu_pct, color="#5cb85c")
axes[1, 1].set_title("API CPU Usage (%)"); axes[1, 1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(f"{OUT}/grafana_system_health.png", dpi=110)
plt.close(fig)

# ─── Model Performance panel ───
days = np.arange(30)
recall = 0.78 + rng.normal(0, 0.01, 30)
recall[18:] = np.linspace(0.78, 0.55, 12)   # degradation starts day 18
pred_legit = 950 + rng.normal(0, 30, 30)
pred_fraud = 30 + rng.normal(0, 5, 30)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
fig.suptitle("Dashboard 2 — Model Performance", fontsize=13, fontweight="bold")

axes[0].plot(days, recall, marker="o", color="#4a7ab8")
axes[0].axhline(0.60, ls="--", color="red", alpha=0.5, label="alert threshold")
axes[0].set_title("Recall over 30 days"); axes[0].set_xlabel("Day")
axes[0].set_ylim(0.4, 0.9); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(days, pred_legit, label="legit", color="#5cb85c")
axes[1].plot(days, pred_fraud, label="fraud", color="#d9534f")
axes[1].set_title("Predictions per day by class"); axes[1].legend()
axes[1].grid(alpha=0.3); axes[1].set_xlabel("Day")

confs = np.concatenate([rng.beta(2, 8, 800), rng.beta(8, 2, 200)])
axes[2].hist(confs, bins=20, color="#4a7ab8", edgecolor="white")
axes[2].set_title("Prediction confidence distribution")
axes[2].set_xlabel("P(fraud)"); axes[2].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(f"{OUT}/grafana_model_performance.png", dpi=110)
plt.close(fig)

# ─── Data Drift panel ───
features = ["V4", "V9", "V12", "V17", "TxnAmt", "card_id"]
drift_series = {}
for f in features:
    base = rng.uniform(0.02, 0.08)
    drift_series[f] = base + np.concatenate([
        rng.normal(0, 0.01, 15),
        np.linspace(0, rng.uniform(0.15, 0.30), 15),
    ])

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
fig.suptitle("Dashboard 3 — Data Drift", fontsize=13, fontweight="bold")

for f, s in drift_series.items():
    axes[0].plot(days, s, label=f)
axes[0].axhline(0.25, ls="--", color="red", alpha=0.5, label="alert threshold")
axes[0].set_title("Feature drift (PSI) per feature over 30 days")
axes[0].set_xlabel("Day"); axes[0].set_ylabel("PSI")
axes[0].legend(fontsize=7, loc="upper left"); axes[0].grid(alpha=0.3)

max_drift = np.max([s for s in drift_series.values()], axis=0)
axes[1].fill_between(days, 0, max_drift, color="#d9534f", alpha=0.3)
axes[1].plot(days, max_drift, color="#d9534f")
axes[1].axhline(0.25, ls="--", color="red", alpha=0.7, label="alert threshold")
axes[1].set_title("Max drift score"); axes[1].set_xlabel("Day")
axes[1].legend(); axes[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(f"{OUT}/grafana_data_drift.png", dpi=110)
plt.close(fig)

print("Saved 3 Grafana mock screenshots to", OUT)
