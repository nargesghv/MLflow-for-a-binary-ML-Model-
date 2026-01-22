import os
import mlflow

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from .cv_search import search_best_candidate
from .evaluate import train_eval_and_log
from .register import enforce_gates, register_model

EXPERIMENT = os.getenv("EXPERIMENT_NAME", "breast-cancer-binary")
MODEL_NAME = os.getenv("MODEL_NAME", "breast-cancer-logreg")

AUC_GATE = float(os.getenv("AUC_GATE", "0.90"))
AP_GATE = float(os.getenv("AP_GATE", "0.90"))
WORKDIR = os.getenv("WORKDIR", "/app/work")

def main():
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(EXPERIMENT)

    data = load_breast_cancer(as_frame=True).frame
    X = data.drop(columns=["target"])
    y = data["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    with mlflow.start_run(run_name="scaled_train_eval_register"):
        mlflow.set_tag("pipeline", "scaled")
        mlflow.log_param("auc_gate", AUC_GATE)
        mlflow.log_param("ap_gate", AP_GATE)

        best = search_best_candidate(X_train, y_train, n_splits=5, random_state=42)
        mlflow.set_tag("best_algo", best.algo)

        report = train_eval_and_log(best, X_train, y_train, X_test, y_test, WORKDIR)
        enforce_gates(report, auc_gate=AUC_GATE, ap_gate=AP_GATE)

        reg = register_model(MODEL_NAME)
        print(f"✅ Registered {MODEL_NAME} v{reg.version} | best={best.algo} | AUC={report['test_auc']:.4f}")

if __name__ == "__main__":
    main()
