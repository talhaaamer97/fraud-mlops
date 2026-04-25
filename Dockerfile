# Inference container for fraud detection API (Task 5 build stage)
FROM python:3.10-slim

WORKDIR /app

# System deps for lightgbm / xgboost
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY models/ ./models/

ENV MODEL_PATH=/app/models/xgboost.joblib
EXPOSE 8000

CMD ["uvicorn", "src.inference_api:app", "--host", "0.0.0.0", "--port", "8000"]
