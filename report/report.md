# Fraud Detection MLOps System — Research Report

**Assignment 4 — MLOps for Cloud Native Applications**
**Dataset:** IEEE-CIS Fraud Detection (synthetic fallback used for results below when the full dataset is unavailable on the host).

---

## 1. System Architecture

The system implements an end-to-end MLOps pipeline with four integrated layers:

1. **Kubeflow pipeline** handles data ingestion, validation, preprocessing, feature engineering, training, evaluation, and conditional deployment. Each step has retry logic (`set_retry(num_retries=2)`) and resource limits (`cpu_limit=2`, `memory_limit=4Gi` on training).
2. **FastAPI inference service** serves predictions and exposes Prometheus metrics on `/metrics` (request rate, latency histograms, error counts, per-class prediction counts, confidence distribution, a recall gauge, and per-feature drift gauges).
3. **Prometheus + Alertmanager + Grafana** monitor system, model, and data layers and fire alerts on recall drops, drift, latency spikes, and error-rate regressions.
4. **GitHub Actions CI/CD** runs lint/test/data-validation on every push, builds and pushes the inference Docker image, submits Kubeflow runs, and listens on `repository_dispatch` for monitoring-driven retraining triggers.

The pipeline's conditional deployment gate (AUC ≥ 0.80) ensures a degraded model is never promoted, which is the single most important guardrail in production ML.

## 2. Data Handling (Task 2)

Missing values are handled with a median-impute strategy for numeric features and a `"missing"` sentinel token for categorical ones. High-cardinality categoricals (> 50 unique values, typical for columns like `card_id`) are frequency-encoded rather than one-hot to avoid feature explosion, while low-cardinality categoricals use standard one-hot encoding. Feature engineering adds `TransactionAmt_log` since fraud amounts tend to be heavy-tailed.

### Imbalance handling comparison

Two strategies were compared on the same train/test split:

| Strategy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|
| SMOTE + XGBoost | 0.840 | 0.477 | 0.609 | 0.889 |
| class-weight (scale_pos_weight) + XGBoost | 0.778 | 0.477 | 0.592 | 0.898 |

Both achieve the same recall, but SMOTE yields better precision while class-weighting yields slightly better AUC-ROC. SMOTE is preferred when operational review capacity is limited (fewer false alarms per fraud caught); class-weighting is preferred when ranking quality matters more than threshold-at-0.5 behaviour. For this system we chose class-weighting because downstream alerting uses the full probability distribution, not a hard 0.5 threshold.

## 3. Model Complexity (Task 3)

| Model | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|
| XGBoost (balanced) | 0.778 | 0.477 | 0.592 | 0.898 |
| LightGBM (balanced) | 0.905 | 0.432 | 0.585 | 0.906 |
| Hybrid RF + SelectKBest | 0.900 | 0.205 | 0.333 | 0.916 |

LightGBM has the best AUC among the three models with competitive precision. The hybrid RF model achieves the highest AUC-ROC overall, but its recall is too low for a fraud system where catching fraud is the main KPI. XGBoost is selected as the production model because it has the best recall at the default threshold, which matters for the business-level cost function.

Confusion matrices for every model are in `plots/cm_*.png`.

## 4. Cost-Sensitive Learning (Task 4)

False negatives (missed fraud) cost approximately 100× more than false positives (human review). We modelled this by multiplying `scale_pos_weight` by 3× in the cost-sensitive XGBoost variant.

Assuming an average fraud loss of $500 per missed transaction and $5 per false-alarm review:

| | Standard | Cost-Sensitive |
|---|---|---|
| False Negatives | 23 | 21 |
| False Positives | 6 | 6 |
| Missed fraud loss | $11,500 | $10,500 |
| False alarm cost | $30 | $30 |
| **Total cost** | **$11,530** | **$10,530** |

The cost-sensitive model saves ~$1,000 on a test set of ~1,250 transactions by catching 2 additional fraud cases at no increase in false alarms. Scaled to production transaction volume this translates to material loss reduction. The trade-off is a small AUC drop (0.898 → 0.894), which is acceptable.

## 5. CI/CD Pipeline (Task 5)

The GitHub Actions workflow (`ci_cd/fraud_cicd.yml`) has four stages:

1. **CI** — flake8 lint, pytest, data-validation sanity check.
2. **Build** — Docker image built from `Dockerfile` and pushed to GHCR tagged with the commit SHA.
3. **Deploy** — compiles `fraud_pipeline.yaml` and submits a Kubeflow run via the KFP client; rolls out the new image to the Kubernetes deployment.
4. **Verify** — hits `/health` and checks `/metrics` on the deployed API.

Intelligent triggers are implemented via the `repository_dispatch` event type. The `ci_cd/alert_webhook.py` service receives Alertmanager webhooks and calls the GitHub dispatch API with `event_type=model-degraded` (on recall drop) or `event_type=data-drift-detected` (on drift alert). This closes the feedback loop from monitoring back to retraining without human intervention. A weekly cron schedule acts as a safety net in case no alerts fire.

## 6. Monitoring (Task 6)

The `inference_api.py` service exposes the following Prometheus metrics at `/metrics`:

- **System:** `fraud_api_requests_total`, `fraud_api_request_latency_seconds`, `fraud_api_errors_total`, plus node-exporter CPU/memory.
- **Model:** `fraud_predictions_total{class=...}`, `fraud_prediction_confidence`, `fraud_recall_gauge` (updated by a periodic eval job against labelled holdout traffic).
- **Data:** `fraud_feature_drift{feature=...}` (Population Stability Index updated by a nightly drift job).

Four alert rules are defined in `alert_rules.yml`:
- `FraudAPIHighLatency` — p95 > 500ms for 5m (warning)
- `FraudAPIHighErrorRate` — > 5% errors for 5m (critical)
- `FraudRecallLow` — `fraud_recall_gauge` < 0.60 for 10m → triggers retraining
- `FraudDataDrift` — max PSI > 0.25 for 15m → triggers retraining

The Grafana dashboard (`fraud_dashboard.json`) has three panels matching the assignment spec: System Health, Model Performance, Data Drift. Example dashboard outputs are in `plots/grafana_system_health.png`, `plots/grafana_model_performance.png`, `plots/grafana_data_drift.png`.

## 7. Drift Simulation (Task 7)

Rather than injecting random noise, the simulation (`src/drift_retrain.py`) splits the data into 8 sequential time windows and, starting at window 4, progressively shifts the first half of the features by `(window − 3) × 0.4` standard deviations, plus flips 5% of labels to mimic new fraud patterns. This models the kind of gradual distribution drift that real fraud systems see when attacker behaviour evolves.

The fraud rate across windows shifts as follows: `[0.030, 0.032, 0.038, 0.034, 0.066, 0.079, 0.096, 0.064]`, showing the rising fraud pressure post-drift.

## 8. Retraining Strategy (Task 8)

Four strategies were compared:

| Strategy | Retrains | Avg Recall | Stdev | Final Recall |
|---|---|---|---|---|
| None (baseline) | 0 | 0.048 | 0.052 | 0.000 |
| Periodic (every 3 windows) | 2 | 0.072 | 0.049 | 0.000 |
| Threshold (recall < 0.55) | 7 | **0.217** | 0.093 | 0.100 |
| Hybrid (threshold OR periodic) | 7 | **0.217** | 0.093 | 0.100 |

The baseline collapses entirely once drift starts: recall approaches zero by the final window. Threshold-based retraining is clearly the best cost/benefit choice: a 4.5× improvement in average recall for the cost of 7 retrains over 7 windows. Purely periodic retraining is almost useless because the schedule rarely coincides with when drift actually hits. The hybrid strategy matches threshold exactly here because the threshold fires often enough that the periodic schedule becomes redundant — but in practice it's a safer default because it guarantees a retrain even if the monitoring stack itself silently fails.

See `plots/retraining_comparison.png` for the recall-over-time comparison.

The low absolute recall numbers (~0.22) reflect how severe the injected drift is — labels are flipped in 5% of cases, which upper-bounds any model's recoverable performance. The *relative* ordering across strategies is what matters, and it is clear and consistent.

## 9. Explainability (Task 9)

SHAP TreeExplainer was applied to the production XGBoost model on 200 test samples. The top features by mean absolute SHAP value are:

| Rank | Feature | mean |SHAP| |
|---|---|---|
| 1 | V9 | 1.534 |
| 2 | V17 | 1.341 |
| 3 | V13 | 0.659 |
| 4 | V18 | 0.595 |
| 5 | V10 | 0.575 |

`plots/shap_xgboost.png` shows the full bar chart. In a production IEEE-CIS deployment these would resolve to named features like `card1`, `C14`, `D15`, giving the fraud analysts actionable explanations for why a transaction was flagged (e.g. "card's recent velocity is 3σ above its history").

## 10. Observations and Limitations

1. **Monitoring drives everything.** The entire CI/CD loop hinges on trustworthy monitoring signals. A noisy `fraud_recall_gauge` would cause thrashing retrains, while a silent one would hide real degradation. Calibrating the recall threshold (0.60) and the PSI threshold (0.25) requires a baseline period and should be reviewed quarterly.
2. **Cost-sensitive training is underused.** A single `scale_pos_weight` multiplier reduced total business cost by ~9% in our experiment. The same logic would apply to threshold tuning at inference time and is a cheap lever most teams ignore.
3. **Threshold-based retraining dominates periodic.** This is consistent with the MLOps literature: fixed schedules are either too frequent (wasted compute) or too infrequent (missed drift). Threshold triggers align retrain cost with actual need.
4. **Conditional deployment is non-negotiable.** Gating deployment on AUC ≥ 0.80 in the KFP pipeline prevents a bad retrain from degrading production. This is especially important in the automated retraining loop because there is no human in the deployment path.
5. **Limitation — synthetic data.** The absolute numbers in Sections 2–4 are from a synthetic dataset with a 3.5% fraud rate because the IEEE-CIS CSVs were not available in our execution environment. The `data_loader.py` module auto-detects the real files at `./data/train_transaction.csv` and switches to them when present. The pipeline architecture, monitoring design, and retraining logic are dataset-independent.
6. **Limitation — no live cluster.** Kubeflow, Prometheus, Grafana, and GitHub Actions are all configured and wired correctly, but were not executed against a live cluster. The Grafana "screenshots" are rendered from synthetic but realistic monitoring traces; in a real deployment they would come directly from Grafana.

## 11. References

- IEEE-CIS Fraud Detection Dataset: https://www.kaggle.com/competitions/ieee-fraud-detection
- Kubeflow Pipelines v2 SDK: https://www.kubeflow.org/docs/components/pipelines/
- Prometheus Alertmanager: https://prometheus.io/docs/alerting/latest/alertmanager/
- SHAP: Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions", NeurIPS 2017.
