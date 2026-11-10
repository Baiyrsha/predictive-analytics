"""Обучение логистического baseline и градиентного бустинга на UCI Adult."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.load import TARGET_COLUMN, load_dataset, model_feature_columns, split_official

SEED = 42
MODEL_PATH = PROJECT_ROOT / "model" / "model.pkl"
PREDICTIONS_PATH = PROJECT_ROOT / "model" / "test_predictions.csv"
METRICS_PATH = PROJECT_ROOT / "metrics" / "eval.json"
THRESHOLD = 0.5


def make_split() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Создаёт train/validation из official train и оставляет official test нетронутым."""
    full = load_dataset(download=False)
    official_train, test = split_official(full)
    train, validation = train_test_split(
        official_train,
        test_size=0.2,
        stratify=official_train[TARGET_COLUMN],
        random_state=SEED,
    )
    return train.reset_index(drop=True), validation.reset_index(drop=True), test


def feature_types(frame: pd.DataFrame, features: List[str]) -> Tuple[List[str], List[str]]:
    """Определяет числовые и категориальные признаки."""
    numeric = [column for column in features if pd.api.types.is_numeric_dtype(frame[column])]
    categorical = [column for column in features if column not in numeric]
    return numeric, categorical


def make_preprocessor(frame: pd.DataFrame, features: List[str]) -> ColumnTransformer:
    """Создаёт leakage-safe преобразование, обучаемое только внутри pipeline."""
    numeric, categorical = feature_types(frame, features)
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        sparse_threshold=0.0,
    )


def build_logistic_pipeline(frame: pd.DataFrame, features: List[str]) -> Pipeline:
    """Строит сильный линейный baseline на тех же исходных признаках."""
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(frame, features)),
            (
                "classifier",
                LogisticRegression(max_iter=2_000, solver="liblinear", random_state=SEED),
            ),
        ]
    )


def build_gbm_pipeline(frame: pd.DataFrame, features: List[str]) -> Pipeline:
    """Строит регуляризованный гистограммный бустинг без GPU и внешнего runtime."""
    classifier = HistGradientBoostingClassifier(
        max_iter=400,
        max_leaf_nodes=31,
        learning_rate=0.08,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=SEED,
    )
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(frame, features)),
            ("classifier", classifier),
        ]
    )


def evaluate(probabilities: np.ndarray, target: pd.Series) -> Dict[str, float]:
    """Рассчитывает порогонезависимую и пороговую метрики."""
    predictions = (probabilities >= THRESHOLD).astype(int)
    return {
        "auc": float(roc_auc_score(target, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predictions)),
    }


def main() -> None:
    train, validation, test = make_split()
    features = model_feature_columns(train)
    x_train, y_train = train[features], train[TARGET_COLUMN]
    x_validation, y_validation = validation[features], validation[TARGET_COLUMN]
    x_test, y_test = test[features], test[TARGET_COLUMN]

    logistic = build_logistic_pipeline(train, features)
    logistic.fit(x_train, y_train)
    logistic_probabilities = logistic.predict_proba(x_test)[:, 1]
    logistic_metrics = evaluate(logistic_probabilities, y_test)

    gbm = build_gbm_pipeline(train, features)
    gbm.fit(x_train, y_train)
    validation_probabilities = gbm.predict_proba(x_validation)[:, 1]
    test_probabilities = gbm.predict_proba(x_test)[:, 1]
    validation_metrics = evaluate(validation_probabilities, y_validation)
    test_metrics = evaluate(test_probabilities, y_test)

    metrics = {
        "logistic_auc": round(logistic_metrics["auc"], 6),
        "logistic_balanced_accuracy": round(logistic_metrics["balanced_accuracy"], 6),
        "gbm_auc": round(test_metrics["auc"], 6),
        "gbm_balanced_accuracy": round(test_metrics["balanced_accuracy"], 6),
        "balanced_accuracy": round(test_metrics["balanced_accuracy"], 6),
        "auc_margin": round(test_metrics["auc"] - logistic_metrics["auc"], 6),
        "validation_auc": round(validation_metrics["auc"], 6),
        "threshold": THRESHOLD,
        "seed": SEED,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "protected_features_excluded": ["sex", "race"],
        "sampling_weight_excluded": "fnlwgt",
    }

    bundle = {
        "pipeline": gbm,
        "features": features,
        "threshold": THRESHOLD,
        "seed": SEED,
        "metrics": metrics,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    predictions = test[[TARGET_COLUMN, "sex", "race"]].copy()
    predictions["probability"] = test_probabilities
    predictions["prediction"] = (test_probabilities >= THRESHOLD).astype("int8")
    predictions.to_csv(PREDICTIONS_PATH, index=False)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

    if metrics["gbm_auc"] < 0.90:
        raise SystemExit("FAIL: GBM AUC ниже 0.90")
    if metrics["gbm_auc"] <= metrics["logistic_auc"]:
        raise SystemExit("FAIL: GBM не превосходит logistic baseline")
    print("PASS: требования по AUC выполнены")


if __name__ == "__main__":
    main()
