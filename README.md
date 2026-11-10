# Predictive Analytics: объяснимый и проверяемый Adult Income

Проект реконструирует сырые файлы UCI Adult, сравнивает логистическую регрессию с HistGradientBoostingClassifier, объясняет решения через SHAP и измеряет групповые разрывы через Fairlearn. Streamlit-панель показывает прогноз, его локальные причины и fairness caveat на одном экране.

## Требования

- Python 3.10+
- CPU, без GPU
- менее 16 ГБ RAM

## Быстрый старт

```bash
make build
make eval
make dashboard
```

`make eval` автоматически загружает отсутствующие `adult.data`, `adult.test`, `adult.names` с UCI, реконструирует таблицу, обучает модели, создаёт SHAP-графики, рассчитывает fairness и запускает тесты.

## Проверяемые артефакты

- `metrics/eval.json` — AUC baseline/GBM, margin и balanced accuracy;
- `metrics/fairness.json` — per-group rates и именованные разрывы по полу и расе;
- `analysis/shap_global.png` — глобальное объяснение;
- `analysis/shap_local.png` — локальное объяснение;
- `model/model.pkl` — полный inference pipeline;
- `dashboard/app.py` — stakeholder dashboard.

## Данные и разбиение

Названия 14 исходных признаков извлекаются из `adult.names`. Загрузчик удаляет служебную строку test, нормализует пробелы, `?` и точки в test-label, типизирует поля и создаёт бинарный target. `fnlwgt` не используется как predictor; `sex` и `race` сохраняются для аудита, но исключены из model features.

Официальный `adult.test` остаётся неизменённым held-out test. `adult.data` детерминированно делится на train/validation со стратификацией и seed 42. Подбор по test не выполняется.

## Очистка

```bash
make clean
```

Команда удаляет только генерируемые модельные, графические и метрические артефакты. Сырые файлы данных не удаляются.
