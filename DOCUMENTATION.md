# MLflow Production Pipeline — Documentation

This document walks through how the pipeline works, why each step exists, and how the pieces fit together. The tone is practical and precise: we explain both the *what* and the *why* in plain language, with a light touch of the underlying ML and stats.

---

## 1. What This System Does

We train a **binary classifier** on the classic Breast Cancer dataset (30 features, benign/malignant), then:

1. **Train** multiple model candidates, pick the best by cross-validation, evaluate on a held-out test set, and enforce **quality gates** before allowing registration.
2. **Register** the approved model in MLflow’s Model Registry.
3. **Serve** predictions via a small REST API that loads the **Production** model and logs each request.
4. **Monitor** incoming inference data for **distribution drift** against a reference snapshot using statistical tests.

The goal is a minimal but **production-style** path: reproducibility, gating, registry, serving, and observability.

---

## 2. Data and Model Assumptions

- **Data**: scikit-learn’s `load_breast_cancer` (30 numeric features, binary target). We use an 80/20 stratified split; the same `random_state=42` keeps experiments comparable.
- **Models**: We search over **Logistic Regression**, **Random Forest**, and **Gradient Boosting** with a small hyperparameter grid. All support `predict_proba` so we can use AUC and average precision.
- **Quality**: We care about **AUC** and **Average Precision (AP)**. The pipeline enforces lower bounds (gates) on both before registering; if either fails, we never promote that run.

These choices are deliberate: tabular data, interpretable metrics, and a small search space keep the pipeline understandable and fast to run.

---

## 3. Training Pipeline, Step by Step

### 3.1 Load and Split

We load the dataset, drop the target, and split into train/test with **stratification** so that class proportions match in both sets. Stratification matters for imbalanced or small datasets; here it mainly keeps evaluation stable across runs.

### 3.2 Candidate Search (Cross-Validation)

We don’t tune on the test set. Instead:

- **Stratified 5-fold CV** on the training set only.
- For each candidate (e.g. Logistic Regression with `C=0.1`), we fit on 4 folds, predict on the 5th, and compute AUC and AP. We repeat for all folds and average.
- We compare candidates by **mean CV AUC** and keep the best one.

This is standard practice: CV gives a more robust estimate of generalization than a single split, and we avoid leaking test information into model choice.

All candidates are logged as **nested MLflow runs** under a parent “candidate search” run, so you can compare them in the UI.

### 3.3 Final Training and Evaluation

We take the best candidate, **retrain on the full training set**, and evaluate on the **held-out test set**. We compute:

- **AUC** and **Average Precision**
- **Best F1 threshold** (grid over 0.05–0.95) and the corresponding **confusion matrix**
- **ROC** and **precision–recall** curves

These are logged as metrics and artifacts. The model is logged with `mlflow.sklearn.log_model` (signature, input example, etc.) so that serving can load it via the registry.

### 3.4 Quality Gates

Before we allow registration, we check:

- `test_auc ≥ AUC_GATE` (default 0.90)
- `test_avg_precision ≥ AP_GATE` (default 0.90)

If either fails, the pipeline **raises an error** and does **not** register. This avoids promoting weak models to Production. You can relax or tighten these via `AUC_GATE` and `AP_GATE`.

### 3.5 Model Registration

If gates pass, we **register** the run’s model artifact under a fixed name (e.g. `breast-cancer-logreg`) in the MLflow Model Registry. Registration alone does **not** set the stage; you **transition** the new version to **Production** in the MLflow UI (or via API). The serving app deliberately loads `models:/<MODEL_NAME>/Production`, so it only ever serves models you’ve explicitly promoted.

---

## 4. Serving

The **serving** component is a **FastAPI** app that:

1. On startup, loads the model from `models:/<MODEL_NAME>/Production` via the MLflow tracking server.
2. Exposes **`/health`** (model URI, readiness) and **`/predict`** (single request: 30 floats → probability and binary label).
3. Appends each prediction to an **inference log** (JSONL: timestamp, features, proba, pred, model_uri).

The log is shared with the monitoring service (e.g. via a mounted volume). Predictions use a 0.5 threshold by default; the F1-optimal threshold from evaluation is stored in the run but not used in this minimal serving layer—you could extend the API to use it if needed.

---

## 5. Drift Monitoring

**Drift** here means that the **distribution of inputs** at inference time differs from the distribution we saw during training. Such shifts can degrade performance even if the model itself is unchanged.

Our monitor:

1. Reads a **reference** dataset: a snapshot of **training inputs** (e.g. `X_train` saved as `reference_X_train.parquet`). This is your “baseline” distribution.
2. Reads the **inference log** produced by the serving app (features only).
3. For each feature, runs a **two-sample Kolmogorov–Smirnov (KS) test** between reference and current inference data.
4. Counts how many features have **p-value < 0.01** and writes a **drift report** (e.g. `drift_report.json`) with per-feature stats and a summary.

The KS test checks whether the two samples come from the same distribution; low p-values suggest they don’t. This is a simple, univariate approach. It won’t catch all forms of drift (e.g. multivariate or label shift), but it’s easy to run and interpret. The report is meant for humans or downstream alerts—e.g. “fraction of drifted features above a threshold” could trigger a model retrain or investigation.

**Reference data**: The training pipeline does not currently write `reference_X_train.parquet` to the `training_reference/` directory. You need to either add a step that saves it (e.g. using `data.save_reference_data`) or supply your own reference file. The monitor expects that path via `REFERENCE_PATH`.

---

## 6. Infrastructure

- **PostgreSQL**: MLflow’s backend store (runs, params, metrics, registered model metadata).
- **MinIO**: S3-compatible object store for artifacts (models, curves, reports). MLflow uses it as `s3://mlflow/`.
- **MLflow server**: Serves the tracking API and the registry; configure it with the Postgres store and MinIO artifact root.

Training runs **outside** the main compose stack (or as an occasional job). It only needs the MLflow tracking URI (and, if using S3/MinIO, the same AWS-style env vars). Serving and monitoring run as containers, with access to the same MLflow server and shared volumes for inference logs and reports.

---

## 7. Summary

| Stage       | Purpose |
|------------|---------|
| **Training** | CV-based candidate search → single best model → test evaluation → gates → register. |
| **Registry** | Store model versions; you promote the chosen one to **Production**. |
| **Serving**  | Load Production model, serve `/predict`, log requests. |
| **Monitoring** | KS-based drift of inference inputs vs. reference; output JSON report. |

Together, this gives you a clear path from training to deployed model, with quality checks and a simple drift signal. The codebase is structured so you can swap in different datasets, metrics, or drift methods while keeping the same overall flow.
