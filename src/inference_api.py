"""
Fraud detection inference API.
Exposes:
  POST /predict       -> classification
  GET  /metrics       -> Prometheus scrape endpoint
  GET  /health        -> readiness probe

Prometheus metrics exposed (Task 6):
  fraud_api_requests_total         (counter)
  fraud_api_request_latency_seconds (histogram)
  fraud_api_errors_total           (counter)
  fraud_predictions_total          (counter, labeled by class)
  fraud_prediction_confidence      (histogram)
  fraud_recall_gauge               (gauge, updated by periodic eval job)
"""
import os
import time
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import (
    Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
)
from fastapi.responses import Response

MODEL_PATH = os.environ.get("MODEL_PATH", "./models/xgboost.joblib")

# Metrics
REQ_COUNTER       = Counter("fraud_api_requests_total", "Total API requests")
ERR_COUNTER       = Counter("fraud_api_errors_total",   "Total API errors")
LATENCY_HIST      = Histogram("fraud_api_request_latency_seconds",
                              "Request latency in seconds")
PRED_COUNTER      = Counter("fraud_predictions_total",
                            "Predictions by class", ["class"])
CONF_HIST         = Histogram("fraud_prediction_confidence",
                              "Prediction confidence distribution",
                              buckets=(0.1, 0.3, 0.5, 0.7, 0.9, 1.0))
RECALL_GAUGE      = Gauge("fraud_recall_gauge", "Latest recall from eval job")
DRIFT_GAUGE       = Gauge("fraud_feature_drift",
                          "Feature drift score", ["feature"])

app = FastAPI(title="Fraud Detection API")

model = None


@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print(f"Loaded model from {MODEL_PATH}")
    else:
        print(f"Warning: {MODEL_PATH} not found; /predict will 503")


class PredictRequest(BaseModel):
    features: list   # list[float]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(req: PredictRequest):
    REQ_COUNTER.inc()
    if model is None:
        ERR_COUNTER.inc()
        raise HTTPException(503, "Model not loaded")
    start = time.time()
    try:
        x = np.array([req.features], dtype=np.float32)
        prob = float(model.predict_proba(x)[0, 1])
        pred = int(prob > 0.5)
        PRED_COUNTER.labels(class_="fraud" if pred else "legit").inc()
        CONF_HIST.observe(prob)
        return {"prediction": pred, "fraud_probability": prob}
    except Exception as e:
        ERR_COUNTER.inc()
        raise HTTPException(500, str(e))
    finally:
        LATENCY_HIST.observe(time.time() - start)
