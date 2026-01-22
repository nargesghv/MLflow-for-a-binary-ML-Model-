import numpy as np
import mlflow

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

from .candidates import candidate_space, build_model, Candidate

def cv_score(model, X, y, n_splits=5, random_state=42):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    aucs, aps = [], []
    for tr, va in cv.split(X, y):
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        y_tr, y_va = y.iloc[tr], y.iloc[va]
        model.fit(X_tr, y_tr)

        # Must support predict_proba for AUC/AP
        proba = model.predict_proba(X_va)[:, 1]
        aucs.append(roc_auc_score(y_va, proba))
        aps.append(average_precision_score(y_va, proba))

    return float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(aps))

def search_best_candidate(X_train, y_train, n_splits=5, random_state=42) -> Candidate:
    best = None
    best_auc = -1.0

    with mlflow.start_run(run_name="candidate_search") as parent:
        mlflow.set_tag("stage", "candidate_search")
        mlflow.log_param("cv_folds", n_splits)

        for cand in candidate_space():
            with mlflow.start_run(run_name=f"{cand.algo}", nested=True):
                mlflow.log_param("algo", cand.algo)
                for k, v in cand.params.items():
                    mlflow.log_param(k, v)

                model = build_model(cand)
                auc_mean, auc_std, ap_mean = cv_score(model, X_train, y_train, n_splits, random_state)

                mlflow.log_metric("cv_auc_mean", auc_mean)
                mlflow.log_metric("cv_auc_std", auc_std)
                mlflow.log_metric("cv_ap_mean", ap_mean)

                if auc_mean > best_auc:
                    best_auc = auc_mean
                    best = cand

        mlflow.log_metric("best_cv_auc", best_auc)
        mlflow.log_param("best_algo", best.algo)
        for k, v in best.params.items():
            mlflow.log_param(f"best_{k}", v)

    return best
