"""
Shared helpers used by the training script and the Streamlit dashboard.

All paths are built from the project root, so scripts work no matter which
directory they are launched from.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# Paths and constants
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "ddos_cleaned.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "ids_model.joblib"

LABEL_MAP = {"BENIGN": 0, "DDoS": 1}
CLASS_NAMES = ["BENIGN", "DDoS"]


# --------------------------------------------------
# Data loading
# --------------------------------------------------

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Same cleaning steps as preprocessing.py."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    df = df.drop_duplicates()
    return df


def load_clean_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the processed dataset and add the numeric Target column."""
    df = clean_dataframe(pd.read_csv(path))
    df["Target"] = df["Label"].map(LABEL_MAP)
    return df


# --------------------------------------------------
# Training
# --------------------------------------------------

def train_and_save(df: pd.DataFrame | None = None, save: bool = True) -> dict:
    """
    Train the baseline Random Forest (same settings as train_model.py)
    and return everything the dashboard needs in one dictionary.
    """
    if df is None:
        df = load_clean_data()

    X = df.drop(columns=["Label", "Target"])
    y = df["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    artifacts = {
        "model": model,
        "scaler": scaler,
        "feature_names": X.columns.tolist(),
        "feature_medians": X_train.median().to_dict(),
        "feature_importance": dict(zip(X.columns, model.feature_importances_)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "report": classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, output_dict=True
        ),
        "test_index": X_test.index.tolist(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    if save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifacts, MODEL_PATH, compress=3)

    return artifacts


def load_artifacts(path: Path = MODEL_PATH) -> dict | None:
    """Return the saved model bundle, or None if it hasn't been trained yet."""
    if not Path(path).exists():
        return None
    return joblib.load(path)


# --------------------------------------------------
# Prediction
# --------------------------------------------------

def prepare_features(df: pd.DataFrame, artifacts: dict):
    """
    Align any dataframe to the model's feature list.
    Non-numeric, infinite or missing values are replaced with the training
    medians. Returns (features, number_of_rows_that_needed_filling).
    """
    X = df.reindex(columns=artifacts["feature_names"])
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    n_filled = int(X.isna().any(axis=1).sum())
    X = X.fillna(pd.Series(artifacts["feature_medians"]))
    return X, n_filled


def predict_flows(artifacts: dict, X: pd.DataFrame):
    """Return (predicted class 0/1, probability of DDoS) for each row."""
    scaled = artifacts["scaler"].transform(X)
    proba = artifacts["model"].predict_proba(scaled)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return pred, proba
