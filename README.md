# Assignment 4 — MLOps Fraud Detection System

End-to-end fraud detection MLOps system using the IEEE-CIS Fraud Detection
dataset, Kubeflow Pipelines, GitHub Actions CI/CD, and Prometheus + Grafana.

## Folder layout

```
assignment4/
├── src/
│   ├── data_loader.py          # Loads IEEE-CIS or synthetic fallback
│   ├── preprocess.py           # Validation + preprocessing (Task 2)
│   ├── train.py                # Models + imbalance + cost-sens + SHAP (Tasks 2,3,4,9)
│   ├── drift_retrain.py        # Drift simulation + retraining strategies (Tasks 7,8)
│   ├── inference_api.py        # FastAPI + Prometheus metrics (Task 6)
│   └── make_grafana_mocks.py   # Generates dashboard screenshots
├── pipeline/
│   ├── fraud_pipeline.py       # Kubeflow DSL (Task 1)
│   └── fraud_pipeline.yaml     # Compiled KFP pipeline
├── ci_cd/
│   ├── fraud_cicd.yml          # GitHub Actions workflow (Task 5)
│   └── alert_webhook.py        # Alertmanager -> CI/CD webhook bridge
├── monitoring/
│   ├── prometheus/
│   │   ├── prometheus.yml      # Scrape config
│   │   ├── alert_rules.yml     # Alert definitions (Task 6 D)
│   │   └── alertmanager.yml
│   └── grafana/
│       └── fraud_dashboard.json # 3-panel dashboard
├── tests/
│   └── test_pipeline.py        # pytest suite for CI
├── plots/                       # Generated plots + dashboard mocks
├── report/
│   └── report.md                # Research report
├── Dockerfile
└── requirements.txt
```

## How to run

```bash
# 1. Install
pip install -r requirements.txt

# 2. (Optional) Download IEEE-CIS CSVs into ./data/
#    https://www.kaggle.com/competitions/ieee-fraud-detection/data
#    Scripts will auto-fall-back to synthetic if missing.

# 3. Train all models + imbalance comparison + SHAP
python src/train.py

# 4. Drift simulation + retraining comparison
python src/drift_retrain.py

# 5. Compile Kubeflow pipeline
python pipeline/fraud_pipeline.py      # -> fraud_pipeline.yaml

# 6. Launch inference API
uvicorn src.inference_api:app --host 0.0.0.0 --port 8000

# 7. Run tests
pytest tests/
```

## Kubeflow deployment

Upload `pipeline/fraud_pipeline.yaml` via the Kubeflow UI, or submit via
the KFP SDK (code included in `ci_cd/fraud_cicd.yml`).

## Monitoring

Run Prometheus with `monitoring/prometheus/prometheus.yml` and import
`monitoring/grafana/fraud_dashboard.json` into Grafana. See
`plots/grafana_*.png` for example dashboard output.

## Task mapping

| Task | File(s) |
|------|---------|
| 1 – KFP pipeline + conditional deploy | `pipeline/fraud_pipeline.py` |
| 2 – Imbalance + missing values + encoding | `src/preprocess.py`, `src/train.py` |
| 3 – XGBoost, LightGBM, hybrid | `src/train.py` |
| 4 – Cost-sensitive learning | `src/train.py` |
| 5 – CI/CD with intelligent triggers | `ci_cd/` |
| 6 – Prometheus + Grafana + alerts | `monitoring/` |
| 7 – Drift simulation | `src/drift_retrain.py` |
| 8 – Retraining strategy comparison | `src/drift_retrain.py` |
| 9 – Explainability (SHAP) | `src/train.py` |
