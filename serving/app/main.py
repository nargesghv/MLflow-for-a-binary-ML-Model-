import os, json
from datetime import datetime, timezone
import numpy as np
import mlflow
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

MODEL_NAME = os.getenv("MODEL_NAME", "breast-cancer-logreg")
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")
INFERENCE_LOG = os.getenv("INFERENCE_LOG_PATH", "/app/inference_logs/inference.jsonl")

class PredictRequest(BaseModel):
    features: List[float]

class PredictResponse(BaseModel):
    proba: float
    pred: int
    model_uri: str

app = FastAPI()
MODEL = None
MODEL_URI = None

@app.on_event("startup")
def load():
    global MODEL, MODEL_URI
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
    MODEL = mlflow.pyfunc.load_model(MODEL_URI)
    os.makedirs(os.path.dirname(INFERENCE_LOG), exist_ok=True)

@app.get("/health")
def health():
    return {"ok": True, "model_uri": MODEL_URI}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if len(req.features) != 30:
        raise HTTPException(400, f"Expected 30 features, got {len(req.features)}")
    x = np.array(req.features, dtype=float).reshape(1, -1)
    out = MODEL.predict(x)

    # handle common pyfunc output shapes
    proba = float(out[0][1]) if hasattr(out[0], "__len__") and len(out[0]) > 1 else float(out[0])
    pred = 1 if proba >= 0.5 else 0

    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "model_uri": MODEL_URI,
        "features": req.features,
        "proba": proba,
        "pred": pred,
    }
    with open(INFERENCE_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")

    return PredictResponse(proba=proba, pred=pred, model_uri=MODEL_URI)
