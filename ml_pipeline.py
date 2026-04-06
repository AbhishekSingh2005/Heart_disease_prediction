"""
Heart Disease Prediction — ML backend.
Uses UCI Cleveland heart disease data; six features aligned with the Streamlit form.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Cleveland dataset column names (UCI)
COLUMN_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

# Features exposed in the prediction form (subset of raw columns)
FEATURE_COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "thalach"]

# Categorical columns for encoding (sex, chest pain type)
CATEGORICAL_FEATURES = ["sex", "cp"]
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach"]

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data(
    url: str | None = None,
) -> pd.DataFrame:
    """
    Load the UCI Cleveland heart disease dataset via pandas.
    Target: 1 = heart disease present, 0 = absent.
    Prefers bundled ``data/processed.cleveland.data`` when present (offline-friendly).
    """
    default_url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/"
        "heart-disease/processed.cleveland.data"
    )
    bundled = Path(__file__).resolve().parent / "data" / "processed.cleveland.data"
    path: str
    if url is not None:
        path = url
    elif bundled.is_file():
        path = str(bundled)
    else:
        path = default_url

    df = pd.read_csv(
        path,
        names=COLUMN_NAMES,
        na_values="?",
        skipinitialspace=True,
    )
    # Cleveland: 0 = no disease; 1–4 = disease stages → binary
    df["target"] = (df["target"] > 0).astype(int)
    return df


def preprocess_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ColumnTransformer]:
    """
    Handle missing values, encode categoricals, scale numerics, split 80/20.

    Returns raw feature frames for train/test and a **fitted** ``ColumnTransformer``.
    """
    df = df.copy()
    # Keep only model features + target
    use = FEATURE_COLUMNS + ["target"]
    df = df[use].dropna()

    X = df[FEATURE_COLUMNS]
    y = df["target"]

    # Numeric: impute median; categorical: impute most_frequent then one-hot
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        # sklearn < 1.2
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", ohe),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor.fit(X_train_df)
    return X_train_df, X_test_df, y_train, y_test, preprocessor


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: ColumnTransformer,
) -> dict[str, Any]:
    """
    Train Decision Tree and KNN with GridSearchCV on preprocessed data.
    Returns fitted pipelines and search objects.
    """
    X_tr = preprocessor.transform(X_train)

    # Decision Tree — no extra scaling beyond column transformer
    dt_pipe = Pipeline(
        steps=[
            ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]
    )
    # We already scaled numerics in preprocessor; tree uses same matrix
    dt_grid = {
        "clf__max_depth": [3, 5, 8, 12, None],
        "clf__min_samples_split": [2, 5, 10],
    }
    dt_search = GridSearchCV(
        dt_pipe,
        dt_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    dt_search.fit(X_tr, y_train)

    # KNN — benefit from uniform feature scale; numerics already scaled in preprocessor
    knn_pipe = Pipeline(
        steps=[
            ("knn", KNeighborsClassifier()),
        ]
    )
    knn_grid = {"knn__n_neighbors": list(range(3, 21, 2))}
    knn_search = GridSearchCV(
        knn_pipe,
        knn_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    knn_search.fit(X_tr, y_train)

    return {
        "preprocessor": preprocessor,
        "decision_tree": dt_search.best_estimator_,
        "knn": knn_search.best_estimator_,
        "dt_best_params": dt_search.best_params_,
        "knn_best_params": knn_search.best_params_,
        "dt_cv_score": float(dt_search.best_score_),
        "knn_cv_score": float(knn_search.best_score_),
    }


def evaluate_models(
    artifacts: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, and confusion matrices for both models."""
    pre = artifacts["preprocessor"]
    X_te = pre.transform(X_test)

    results: dict[str, Any] = {}
    for name, key in [("Decision Tree", "decision_tree"), ("KNN", "knn")]:
        model = artifacts[key]
        y_pred = model.predict(X_te)
        proba = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_te)[:, 1]

        results[name] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "y_pred": y_pred,
            "y_proba": proba,
        }
    return results


def predict(
    artifacts: dict[str, Any],
    age: float,
    sex_label: str,
    cp_label: str,
    trestbps: float,
    chol: float,
    thalach: float,
    model_name: str = "Decision Tree",
) -> tuple[int, float]:
    """
    Predict heart disease (1) or not (0) and return positive-class probability.

    sex_label: 'Male' or 'Female'
    cp_label: one of the chest pain type strings used in the UI
    """
    sex_map = {"Male": 1, "Female": 0}
    # Match UCI: 1 typical angina, 2 atypical, 3 non-anginal, 4 asymptomatic
    cp_map = {
        "Typical angina (1)": 1,
        "Atypical angina (2)": 2,
        "Non-anginal pain (3)": 3,
        "Asymptomatic (4)": 4,
    }
    row = pd.DataFrame(
        [
            {
                "age": age,
                "sex": sex_map[sex_label],
                "cp": cp_map[cp_label],
                "trestbps": trestbps,
                "chol": chol,
                "thalach": thalach,
            }
        ]
    )

    pre = artifacts["preprocessor"]
    X = pre.transform(row)

    model_key = "decision_tree" if model_name == "Decision Tree" else "knn"
    model = artifacts[model_key]
    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0, 1])
    return pred, proba


def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Basic info for Streamlit sidebar / overview."""
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
    }
