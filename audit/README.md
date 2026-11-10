# Аудит проекта

## Автоматическая проверка

На машине с Python 3.10+:

```bash
make build
make clean
make eval
```

Проверка должна подтвердить:

- `metrics/eval.json`: `gbm_auc >= 0.90` и `gbm_auc > logistic_auc`;
- наличие `analysis/shap_global.png` и `analysis/shap_local.png`;
- минимум два ключа с `difference` в `metrics/fairness.json`;
- обязательные заголовки `REPORT.md` и `MODEL_CARD.md`;
- успешный запуск `make dashboard` и одновременное отображение prediction, local SHAP explanation и fairness caveat.

## Устная защита

Каждый участник должен без конспекта объяснить затронутые им функции, в частности:

- почему `adult.test` очищается иначе, чем `adult.data`;
- почему `fnlwgt`, `sex` и `race` не входят в predictors;
- где предотвращена утечка test и preprocessing leakage;
- почему ROC-AUC дополняется balanced accuracy;
- чем demographic parity отличается от equalized odds;
- почему SHAP не является причинным объяснением;
- какие proxy защищённых атрибутов обнаружены;
- почему dashboard показывает fairness caveat рядом с прогнозом.

## Командная история

До сдачи история Git должна показывать отдельные этапы data → baseline → GBM → SHAP → fairness → model card → dashboard. Команда должна состоять из 2–3 участников с реальными коммитами каждого; этот организационный критерий не заменяется автоматическими тестами.
