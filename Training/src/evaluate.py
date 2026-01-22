import os, json
import numpy as np
import matplotlib.pyplot as plt

import mlflow
from mlflow.models.signature import infer_signature

from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve,
    precision_recall_curve, confusion_matrix
)

from .candidates import build_model, Candidate

def best_f1_threshold(y_true, proba):
    thresholds = np.linspace(0.05, 0.95, 19)
    best = (0.5, -1.0)
    for t in thresholds:
        pred = (proba >= t).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best

def plot_curve(x, y, xlabel, ylabel, title, path):
    plt.figure()
    plt.plot(x, y)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.savefig(path, bbox_inches="tight")
    plt.close()

def train_eval_and_log(best: Candidate, X_train, y_train, X_test, y_test, workdir: str):
    os.makedirs(workdir, exist_ok=True)
    model = build_model(best)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, proba))
    ap = float(average_precision_score(y_test, proba))

    thr, f1 = best_f1_threshold(y_test.to_numpy(), proba)
    pred = (proba >= thr).astype(int)
    cm = confusion_matrix(y_test, pred)

    # Artifacts
    fpr, tpr, _ = roc_curve(y_test, proba)
    p, r, _ = precision_recall_curve(y_test, proba)

    roc_path = os.path.join(workdir, "roc.png")
    pr_path = os.path.join(workdir, "pr.png")
    report_path = os.path.join(workdir, "eval_report.json")

    plot_curve(fpr, tpr, "FPR", "TPR", "ROC", roc_path)
    plot_curve(r, p, "Recall", "Precision", "PR Curve", pr_path)

    report = {
        "algo": best.algo,
        "params": best.params,
        "test_auc": auc,
        "test_avg_precision": ap,
        "best_threshold_f1": thr,
        "best_f1": f1,
        "confusion_matrix": cm.tolist(),
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # Log to MLflow
    mlflow.set_tag("stage", "final_evaluation")
    mlflow.log_metric("test_auc", auc)
    mlflow.log_metric("test_avg_precision", ap)
    mlflow.log_metric("best_threshold_f1", thr)
    mlflow.log_metric("best_f1", f1)

    mlflow.log_artifact(roc_path)
    mlflow.log_artifact(pr_path)
    mlflow.log_artifact(report_path)

    signature = infer_signature(X_test, model.predict_proba(X_test))
    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        signature=signature,
        input_example=X_test.iloc[:5],
    )

    return report

