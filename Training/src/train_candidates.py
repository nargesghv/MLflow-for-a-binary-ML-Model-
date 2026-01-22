import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

import mlflow

def candidate_space():
    # small grid to start; we can expand later
    Cs = [0.01, 0.1, 1.0, 10.0]
    penalties = ["l2"]
    solvers = ["lbfgs"]
    for C in Cs:
        for pen in penalties:
            for sol in solvers:
                yield {"C": C, "penalty": pen, "solver": sol}

def build_model(params):
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000,
                C=params["C"],
                penalty=params["penalty"],
                solver=params["solver"],
            ))
        ]
    )

def cross_val_score_model(model, X, y, n_splits=5, random_state=42):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    aucs, aps = [], []
    for train_idx, val_idx in cv.split(X, y):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_va)[:, 1]
        aucs.append(roc_auc_score(y_va, proba))
        aps.append(average_precision_score(y_va, proba))
    return float(np.mean(aucs)), float(np.mean(aps)), float(np.std(aucs))

def train_candidates(X_train, y_train, random_state=42):
    """
    Logs each candidate as a nested MLflow run.
    Returns best params by CV AUC.
    """
    best = {"cv_auc": -1.0, "params": None}

    with mlflow.start_run(run_name="train_candidates") as parent:
        mlflow.set_tag("stage", "candidate_search")
        for params in candidate_space():
            with mlflow.start_run(run_name=f"C={params['C']}", nested=True):
                mlflow.log_params(params)
                model = build_model(params)
                cv_auc, cv_ap, cv_auc_std = cross_val_score_model(
                    model, X_train, y_train, n_splits=5, random_state=random_state
                )
                mlflow.log_metric("cv_auc_mean", cv_auc)
                mlflow.log_metric("cv_auc_std", cv_auc_std)
                mlflow.log_metric("cv_ap_mean", cv_ap)

                if cv_auc > best["cv_auc"]:
                    best = {"cv_auc": cv_auc, "params": params}

        mlflow.log_metric("best_cv_auc", best["cv_auc"])
        mlflow.log_params({f"best_{k}": v for k, v in best["params"].items()})
        return best["params"]

