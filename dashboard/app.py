"""Streamlit-панель: решение, локальное объяснение и fairness caveat."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis.explain import local_contributions
from model.train import MODEL_PATH, make_split

FAIRNESS_PATH = PROJECT_ROOT / "metrics" / "fairness.json"

st.set_page_config(page_title="Adult Income — ответственное решение", layout="wide")
st.title("Объяснимое предсказание дохода")
st.caption("Демонстрационный анализ UCI Adult; не использовать для кредитных, кадровых или иных решений о людях.")

if not MODEL_PATH.exists() or not FAIRNESS_PATH.exists():
    st.error("Нет артефактов модели. Выполните `make eval`.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
_, _, test = make_split()
fairness = json.loads(FAIRNESS_PATH.read_text(encoding="utf-8"))

row_index = st.number_input(
    "Номер записи из неизменённого тестового набора",
    min_value=0,
    max_value=len(test) - 1,
    value=0,
    step=1,
)
row_index = int(row_index)
probability, contributions = local_contributions(bundle, row_index)
threshold = float(bundle["threshold"])
decision = probability >= threshold

prediction_column, context_column = st.columns([1, 2])
with prediction_column:
    st.subheader("Автоматизированное решение")
    st.metric("Вероятность дохода >50K", f"{probability:.1%}")
    if decision:
        st.success(f"Решение: выше порога {threshold:.0%}")
    else:
        st.warning(f"Решение: ниже порога {threshold:.0%}")
    st.write(f"Фактический класс в наборе: **{int(test.iloc[row_index]['income'])}**")

with context_column:
    st.subheader("Исходная запись")
    visible = bundle["features"] + ["sex", "race"]
    st.dataframe(test.iloc[[row_index]][visible], hide_index=True, use_container_width=True)

st.subheader("Почему модель приняла это решение")
contribution_frame = pd.DataFrame(contributions)
contribution_frame["влияние"] = contribution_frame["shap"].abs()
st.bar_chart(
    contribution_frame.set_index("feature")["shap"],
    horizontal=True,
    color="#4C78A8",
)
st.dataframe(
    contribution_frame[["feature", "direction", "shap"]].rename(
        columns={"feature": "Признак", "direction": "Направление", "shap": "SHAP-вклад"}
    ),
    hide_index=True,
    use_container_width=True,
)
st.caption("SHAP-вклад дан в пространстве raw score: знак показывает направление, а модуль — силу влияния.")

sex_gap = fairness["sex_demographic_parity_difference"]
race_gap = fairness["race_equalized_odds_difference"]
sex_group = str(test.iloc[row_index]["sex"])
race_group = str(test.iloc[row_index]["race"])
st.error(
    "Fairness caveat: решение относится к группам "
    f"sex={sex_group}, race={race_group}. На official test demographic parity difference "
    f"по полу = {sex_gap:.3f}, equalized odds difference по расе = {race_gap:.3f}. "
    "Защищённые признаки исключены из модели, но связанные признаки могут служить прокси. "
    "Результат требует человеческого пересмотра."
)

with st.expander("О прозрачности и ограничениях"):
    st.write(
        "Решение получено автоматически моделью HistGradientBoostingClassifier на данных переписи США 1994 года. "
        "Показаны основные локальные факторы и измеренные групповые различия. Изменение порога "
        "меняет как число положительных решений, так и fairness-метрики."
    )
