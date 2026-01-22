import os, json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

INFERENCE_LOG = os.getenv("INFERENCE_LOG_PATH", "/app/inference_logs/inference.jsonl")
REF_PATH = os.getenv("REFERENCE_PATH", "/app/reference/reference_X_train.parquet")
OUT_PATH = os.getenv("REPORT_PATH", "/app/reports/drift_report.json")

def load_inference(path):
    rows = []
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame()
    X = pd.DataFrame([r["features"] for r in rows])
    X.columns = [f"f{i}" for i in range(X.shape[1])]
    return X

def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    ref = pd.read_parquet(REF_PATH).copy()
    ref.columns = [f"f{i}" for i in range(ref.shape[1])]

    cur = load_inference(INFERENCE_LOG)
    if cur.empty:
        report = {"status": "no_inference_data_yet"}
        with open(OUT_PATH, "w") as f:
            json.dump(report, f, indent=2)
        print("No inference data yet.")
        return

    results = {}
    drifted = 0
    for c in ref.columns:
        stat, p = ks_2samp(ref[c].values, cur[c].values)
        results[c] = {"ks_stat": float(stat), "p_value": float(p)}
        if p < 0.01:
            drifted += 1

    report = {
        "n_reference": int(len(ref)),
        "n_current": int(len(cur)),
        "drifted_features_p_lt_0_01": drifted,
        "total_features": int(ref.shape[1]),
        "fraction_drifted": float(drifted / ref.shape[1]),
        "per_feature": results,
    }

    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Drift report written to {OUT_PATH}. Fraction drifted={report['fraction_drifted']:.3f}")

if __name__ == "__main__":
    main()
