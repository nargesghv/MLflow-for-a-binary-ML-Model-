from dataclasses import dataclass
from typing import Dict, Any, Iterable, Tuple

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

@dataclass(frozen=True)
class Candidate:
    algo: str
    params: Dict[str, Any]

def candidate_space() -> Iterable[Candidate]:
    # Logistic Regression candidates (regularization scaling)
    for C in [0.01, 0.1, 1.0, 10.0]:
        yield Candidate("logreg", {"C": C})

    # Random Forest candidates (variance/bias tradeoffs via depth/trees)
    for n_estimators in [200, 500]:
        for max_depth in [None, 5, 10]:
            yield Candidate("rf", {"n_estimators": n_estimators, "max_depth": max_depth})

    # Gradient Boosting candidates (additive model, often strong on tabular)
    for lr in [0.05, 0.1]:
        for n_estimators in [200, 400]:
            yield Candidate("gb", {"learning_rate": lr, "n_estimators": n_estimators})

def build_model(c: Candidate) -> Pipeline:
    if c.algo == "logreg":
        clf = LogisticRegression(max_iter=3000, C=c.params["C"])
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    if c.algo == "rf":
        clf = RandomForestClassifier(
            n_estimators=c.params["n_estimators"],
            max_depth=c.params["max_depth"],
            random_state=42,
            n_jobs=-1,
        )
        # no scaler needed for trees, but keep pipeline consistent
        return Pipeline([("clf", clf)])

    if c.algo == "gb":
        clf = GradientBoostingClassifier(
            learning_rate=c.params["learning_rate"],
            n_estimators=c.params["n_estimators"],
            random_state=42,
        )
        return Pipeline([("clf", clf)])

    raise ValueError(f"Unknown algo: {c.algo}")
