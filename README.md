# MLflow Production Pipeline

A production-ready MLflow setup for training, registering, serving, and monitoring a binary classification model (Breast Cancer dataset). The stack runs on Docker Compose with PostgreSQL, MinIO, MLflow, a FastAPI inference API, and drift monitoring.

**Repository:** [https://github.com/nargesghv/MLflow-for-a-binary-ML-Model-](https://github.com/nargesghv/MLflow-for-a-binary-ML-Model-)

---

## Full closed-loop system

The diagram below shows how **user ML code** (training, serving, or any client) talks to the MLflow infrastructure: the **Tracking Server** stores **metadata** (runs, params, metrics, tags) in **PostgreSQL** and uses **S3-compatible storage** (MinIO) for **artifacts** (models, plots, configs). The Tracking Server can act as an artifact proxy. This matches the `postgres` + `minio` + `mlflow` setup in `docker-compose.yml`.

![Full closed-loop MLflow infrastructure](Files/scenario.png)

*Metadata flow (1a–1d):* Client → Tracking Server → PostgreSQL. *Artifact flow (2a–2d):* Client → Tracking Server / artifact store (e.g. `s3://mlflow/`). Training, serving, and monitoring all use this infrastructure.

---

## Overview

| Component   | Role |
|------------|------|
| **PostgreSQL** | MLflow backend store (runs, params, metrics) |
| **MinIO**      | S3-compatible artifact store (models, plots) |
| **MLflow**     | Tracking server + Model Registry |
| **Training**   | Candidate search, evaluation, quality gates, model registration |
| **Serving**    | FastAPI app that loads `Production` model and logs predictions |
| **Monitoring** | Drift checks (KS-test) vs. reference data; writes JSON report |

**MLflow run lifecycle:** every tracked experiment follows `start_run()` → `log params / metrics / artifacts` → `end_run()`. Training and evaluation use this pattern; the diagram below summarizes it.

![MLflow run lifecycle](Files/mlflow.png)

---

## Prerequisites

- **Docker** and **Docker Compose**
- **Python 3.11+** (only if you run training or monitoring outside Docker)

---

## Quick Start

### 1. Start infrastructure and services

```bash
docker compose up -d postgres minio mlflow
```

Wait until MLflow is up (e.g. `http://localhost:5000` responds).

### 2. Run training

Training runs **outside** the compose stack. Use the same `MODEL_NAME` as serving.

```bash
# From project root
docker build -t training ./Training

docker run --rm --network host \
  -e MLFLOW_TRACKING_URI=http://localhost:5000 \
  -e MODEL_NAME=breast-cancer-logreg \
  -e AUC_GATE=0.90 \
  -e AP_GATE=0.90 \
  training
```

Ensure MLflow and MinIO are reachable. If you use MinIO for artifacts, set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `MLFLOW_S3_ENDPOINT_URL` as in the compose setup.

### 3. Promote model to Production

1. Open **http://localhost:5000** → **Models** → **breast-cancer-logreg**.
2. Select the new version from the latest run.
3. **Transition** it to **Production**.

### 4. Start serving and monitoring

Serving uses `MLFLOW_TRACKING_URI=http://mlflow:5000` so it can reach MLflow on the Docker network.

```bash
docker compose up -d serving monitoring
```

### 5. Call the API

```bash
# Health check
curl http://localhost:8000/health

# Predict (30 features for Breast Cancer)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.1, 0.2, ...]}'   # 30 floats
```

### 6. Drift monitoring

The monitor reads inference logs from the shared volume and compares them to reference data via KS-tests.

- **Reference**: `./training_reference/reference_X_train.parquet`  
  The pipeline does not write this yet. Either:
  - Save `X_train` to that path after training (e.g. small script or add `save_reference_data` to the pipeline), or  
  - Use an existing reference snapshot you maintain.
- **Inference log**: `./serving/inference_logs/inference.jsonl` (written by the serving app).
- **Report**: `./monitoring_reports/drift_report.json`.

Run the monitor (e.g. on a schedule):

```bash
docker compose run --rm monitoring
```

---

## Project layout

```
├── docker-compose.yml    # postgres, minio, mlflow, serving, monitoring
├── .gitignore
├── GITHUB_PUSH.md        # Steps to push this project to GitHub
├── push-to-github.ps1    # Helper script to push (finds Git, runs init/add/commit/push)
├── Files/
│   ├── scenario.png      # Full closed-loop MLflow infrastructure diagram
│   └── mlflow.png        # MLflow run lifecycle (start_run → log → end_run)
├── mlflow/
│   └── Dockerfile        # MLflow server + psycopg2
├── Training/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── src/
│       ├── pipeline.py   # main entry: data → CV search → eval → gates → register
│       ├── candidates.py # model space (logreg, RF, GB)
│       ├── cv_search.py  # stratified CV, best-by-AUC
│       ├── evaluate.py   # train, metrics, MLflow logging, sklearn log_model
│       ├── register.py   # quality gates (AUC/AP), register_model
│       ├── config.py     # env-based config
│       └── data.py       # load/split, save_reference_data (for drift)
├── serving/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app/
│       └── main.py       # FastAPI, /health, /predict, inference logging
├── monitoring/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── src/
│       └── monitor.py    # KS drift vs reference, JSON report
├── training_reference/   # reference_X_train.parquet for drift (you provide)
├── serving/inference_logs/   # inference.jsonl (created by serving)
└── monitoring_reports/   # drift_report.json (created by monitor)
```

---

## Environment variables

| Service    | Variable | Description |
|-----------|----------|-------------|
| Training  | `MLFLOW_TRACKING_URI` | MLflow server URL (required) |
|           | `MODEL_NAME` | Model name in registry (default: `breast-cancer-logreg`) |
|           | `EXPERIMENT_NAME` | MLflow experiment (default: `breast-cancer-binary`) |
|           | `AUC_GATE`, `AP_GATE` | Min. test AUC / avg precision to pass gates |
| Serving   | `MLFLOW_TRACKING_URI` | MLflow server (use `http://mlflow:5000` in compose) |
|           | `MODEL_NAME`, `MODEL_STAGE` | Model to load (default: `Production`) |
|           | `INFERENCE_LOG_PATH` | Path for inference JSONL log |
| Monitoring| `INFERENCE_LOG_PATH` | Same log as serving |
|           | `REFERENCE_PATH` | Reference parquet for drift |
|           | `REPORT_PATH` | Output drift report path |

---

## Optional: Run training in the compose network

To use `http://mlflow:5000` and MinIO from a container:

1. Add a `training` service to `docker-compose.yml` (build `./Training`, same env as MLflow for S3).
2. Run once:  
   `docker compose run --rm training`  
3. Promote the new version to **Production**, then restart **serving**.

---

## Troubleshooting

- **Serving can’t reach MLflow**  
  Use `MLFLOW_TRACKING_URI=http://mlflow:5000` when serving runs in Docker Compose. Avoid hardcoded container IPs.

- **Model not found / 500 on /predict**  
  Ensure a model version is **Production**. Check **Models** in the MLflow UI.

- **No inference data yet**  
  The drift monitor prints this if the log is empty. Send a few `/predict` requests first.

- **Reference file missing**  
  Create `training_reference/reference_X_train.parquet` (same schema as training features). Use `data.save_reference_data` or your own export.

---

## License

See repository license.
