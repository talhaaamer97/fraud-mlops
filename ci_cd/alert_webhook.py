"""
Alertmanager webhook receiver.

When Prometheus fires an alert (recall drop or data drift), Alertmanager
POSTs here, and this service calls the GitHub `repository_dispatch` API
to trigger the retraining CI/CD pipeline (Task 5 Stage 4 — intelligent trigger).
"""
import os
import requests
from fastapi import FastAPI, Request

GH_TOKEN = os.environ["GITHUB_TOKEN"]
GH_REPO  = os.environ["GITHUB_REPO"]   # e.g. "username/fraud-detection"

app = FastAPI()


@app.post("/alert")
async def receive_alert(req: Request):
    payload = await req.json()
    for alert in payload.get("alerts", []):
        name = alert["labels"].get("alertname", "")
        if name == "FraudRecallLow":
            event = "model-degraded"
        elif name == "FraudDataDrift":
            event = "data-drift-detected"
        else:
            continue

        r = requests.post(
            f"https://api.github.com/repos/{GH_REPO}/dispatches",
            headers={
                "Authorization": f"Bearer {GH_TOKEN}",
                "Accept": "application/vnd.github+json",
            },
            json={"event_type": event, "client_payload": alert["labels"]},
        )
        print(f"Dispatched {event}: {r.status_code}")
    return {"status": "ok"}
