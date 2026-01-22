import mlflow

def enforce_gates(report, auc_gate=0.90, ap_gate=0.90):
    failures = []
    if report["test_auc"] < auc_gate:
        failures.append(f"AUC {report['test_auc']:.4f} < {auc_gate:.2f}")
    if report["test_avg_precision"] < ap_gate:
        failures.append(f"AP {report['test_avg_precision']:.4f} < {ap_gate:.2f}")
    if failures:
        raise RuntimeError("Gate failed: " + " | ".join(failures))

def register_model(model_name: str):
    run_id = mlflow.active_run().info.run_id
    model_uri = f"runs:/{run_id}/model"
    return mlflow.register_model(model_uri, model_name)
