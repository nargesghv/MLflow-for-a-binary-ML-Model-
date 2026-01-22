import os
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

def load_dataset() -> pd.DataFrame:
    data = load_breast_cancer(as_frame=True)
    return data.frame.copy()

def split(df: pd.DataFrame, target_col="target", test_size=0.2, random_state=42):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test

def save_reference_data(workdir: str, X_train: pd.DataFrame) -> str:
    """
    Save a reference dataset snapshot for later drift monitoring.
    In real systems you'd version this (DVC/lakehouse).
    """
    os.makedirs(workdir, exist_ok=True)
    path = os.path.join(workdir, "reference_X_train.parquet")
    X_train.to_parquet(path, index=False)
    return path
