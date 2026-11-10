"""Групповой fairness-аудит тестовых предсказаний по полу и расе."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.load import TARGET_COLUMN
from model.train import PREDICTIONS_PATH

OUTPUT_PATH = PROJECT_ROOT / "metrics" / "fairness.json"


def _round(value: float) -> float:
    return round(float(value), 6)


def group_metrics(frame: pd.DataFrame, sensitive_column: str) -> Dict[str, Dict[str, float]]:
    """Считает per-group rates и размеры групп через Fairlearn MetricFrame."""
    metric_frame = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "true_positive_rate": true_positive_rate,
            "false_positive_rate": false_positive_rate,
            "accuracy": accuracy_score,
        },
        y_true=frame[TARGET_COLUMN],
        y_pred=frame["prediction"],
        sensitive_features=frame[sensitive_column].fillna("Unknown"),
    )
    result: Dict[str, Dict[str, float]] = {}
    sensitive = frame[sensitive_column].fillna("Unknown")
    for group, row in metric_frame.by_group.iterrows():
        mask = sensitive == group
        result[str(group)] = {
            "count": int(mask.sum()),
            "base_rate": _round(frame.loc[mask, TARGET_COLUMN].mean()),
            **{name: _round(value) for name, value in row.items()},
        }
    return result


def calculate_fairness(frame: pd.DataFrame) -> Dict[str, object]:
    """Возвращает именованные разрывы и подробные срезы по двум атрибутам."""
    y_true = frame[TARGET_COLUMN]
    y_pred = frame["prediction"]
    sex = frame["sex"].fillna("Unknown")
    race = frame["race"].fillna("Unknown")

    result: Dict[str, object] = {
        "sex_demographic_parity_difference": _round(
            demographic_parity_difference(y_true, y_pred, sensitive_features=sex)
        ),
        "sex_equalized_odds_difference": _round(
            equalized_odds_difference(y_true, y_pred, sensitive_features=sex)
        ),
        "race_demographic_parity_difference": _round(
            demographic_parity_difference(y_true, y_pred, sensitive_features=race)
        ),
        "race_equalized_odds_difference": _round(
            equalized_odds_difference(y_true, y_pred, sensitive_features=race)
        ),
        "by_sex": group_metrics(frame, "sex"),
        "by_race": group_metrics(frame, "race"),
        "test_rows": int(len(frame)),
        "note": "Разрывы измерены на неизменённом official test при threshold модели; mitigation не применялся.",
    }
    return result


def main() -> None:
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError("Сначала запустите model/train.py")
    frame = pd.read_csv(PREDICTIONS_PATH)
    result = calculate_fairness(frame)
    named_gaps = [key for key in result if "difference" in key]
    if len(named_gaps) < 2:
        raise SystemExit("FAIL: не рассчитаны минимум два именованных fairness-разрыва")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"PASS: рассчитано именованных разрывов: {len(named_gaps)}")


if __name__ == "__main__":
    main()
