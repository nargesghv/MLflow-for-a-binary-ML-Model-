import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    experiment_name: str = os.getenv("EXPERIMENT_NAME", "breast-cancer-binary")
    model_name: str = os.getenv("MODEL_NAME", "breast-cancer-logreg")

    # Quality gates
    auc_gate: float = float(os.getenv("AUC_GATE", "0.80"))
    ap_gate: float = float(os.getenv("AP_GATE", "0.80"))  # Avg precision gate

    # Data split
    test_size: float = float(os.getenv("TEST_SIZE", "0.2"))
    random_state: int = int(os.getenv("RANDOM_STATE", "42"))

    # Where we store intermediate artifacts inside container
    workdir: str = os.getenv("WORKDIR", "/app/work")
