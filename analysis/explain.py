"""Глобальные и локальные SHAP-объяснения для градиентного бустинга."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.load import TARGET_COLUMN
from model.train import MODEL_PATH, make_split

GLOBAL_PATH = PROJECT_ROOT / "analysis" / "shap_global.png"
LOCAL_PATH = PROJECT_ROOT / "analysis" / "shap_local.png"
VALUES_PATH = PROJECT_ROOT / "analysis" / "shap_values.json"
SAMPLE_SIZE = 2_000
LOCAL_INDEX = 0


def transformed_test(bundle: Dict[str, object]):
    """Преобразует тот же official test и возвращает понятные имена one-hot признаков."""
    _, _, test = make_split()
    pipeline = bundle["pipeline"]
    features = bundle["features"]
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(test[features])
    names = preprocessor.get_feature_names_out().tolist()
    return test, transformed, names


def calculate_explanations(bundle: Dict[str, object]):
    """Создаёт TreeExplainer и SHAP-значения для воспроизводимой подвыборки."""
    test, transformed, names = transformed_test(bundle)
    classifier = bundle["pipeline"].named_steps["classifier"]
    sample_count = min(SAMPLE_SIZE, transformed.shape[0])
    rng = np.random.default_rng(bundle["seed"])
    indices = np.sort(rng.choice(transformed.shape[0], size=sample_count, replace=False))
    sample = transformed[indices]
    if hasattr(sample, "toarray"):
        sample = sample.toarray()
    explainer = shap.TreeExplainer(classifier)
    explanation = explainer(sample)
    return test, transformed, names, explainer, explanation, indices


def local_contributions(bundle: Dict[str, object], row_index: int, limit: int = 8) -> Tuple[float, List[Dict[str, object]]]:
    """Возвращает вероятность и наиболее сильные локальные SHAP-факторы строки test."""
    test, transformed, names = transformed_test(bundle)
    if row_index < 0 or row_index >= len(test):
        raise IndexError("Индекс строки находится вне test-набора")
    classifier = bundle["pipeline"].named_steps["classifier"]
    row = transformed[[row_index]]
    if hasattr(row, "toarray"):
        row = row.toarray()
    explainer = shap.TreeExplainer(classifier)
    explanation = explainer(row)
    values = explanation.values[0]
    order = np.argsort(np.abs(values))[::-1][:limit]
    contributions = [
        {
            "feature": names[index],
            "value": float(explanation.data[0][index]),
            "shap": float(values[index]),
            "direction": "повышает" if values[index] > 0 else "понижает",
        }
        for index in order
    ]
    probability = float(bundle["pipeline"].predict_proba(test.iloc[[row_index]][bundle["features"]])[:, 1][0])
    return probability, contributions


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Сначала запустите model/train.py")
    bundle = joblib.load(MODEL_PATH)
    test, transformed, names, explainer, explanation, indices = calculate_explanations(bundle)

    plt.figure()
    shap.summary_plot(explanation.values, explanation.data, feature_names=names, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(GLOBAL_PATH, dpi=160, bbox_inches="tight")
    plt.close()

    local_row = transformed[[LOCAL_INDEX]]
    if hasattr(local_row, "toarray"):
        local_row = local_row.toarray()
    raw_local = explainer(local_row)[0]
    local_explanation = shap.Explanation(
        values=raw_local.values,
        base_values=raw_local.base_values,
        data=raw_local.data,
        feature_names=names,
    )
    shap.plots.waterfall(local_explanation, max_display=12, show=False)
    plt.tight_layout()
    plt.savefig(LOCAL_PATH, dpi=160, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(explanation.values).mean(axis=0)
    top_indices = np.argsort(mean_abs)[::-1][:20]
    summary = {
        "sample_size": int(len(indices)),
        "local_test_index": LOCAL_INDEX,
        "top_global_features": [
            {"feature": names[index], "mean_abs_shap": round(float(mean_abs[index]), 6)}
            for index in top_indices
        ],
    }
    VALUES_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"SHAP-графики сохранены: {GLOBAL_PATH}, {LOCAL_PATH}")


if __name__ == "__main__":
    main()
