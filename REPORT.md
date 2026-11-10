# Predictive Analytics Report

## What I Built

Построен воспроизводимый analysis-first пайплайн для UCI Adult / Census Income:

- реконструкция типизированной таблицы из `adult.data`, `adult.test` и `adult.names`;
- leakage-safe logistic regression baseline и `HistGradientBoostingClassifier`;
- глобальное и локальное объяснение через SHAP `TreeExplainer`;
- Fairlearn-аудит по `sex` и `race`;
- Streamlit dashboard, объединяющий вероятность, решение, локальные причины и fairness caveat;
- `make eval`, который создаёт метрики и графики, запускает тесты и завершает работу с ошибкой при нарушении floor.

## Data Reconstruction

`data/load.py` не предполагает готовую таблицу: схема 14 признаков извлекается из строк с двоеточием в `adult.names`, после чего target `income` добавляется явно. Использован стандартный `csv.reader`, а DataFrame создаётся только после обработки каждой сырой строки.

Приняты следующие решения очистки:

1. первая строка `adult.test`, начинающаяся с `|`, удаляется как служебная;
2. пробелы вокруг каждого поля снимаются, чтобы значения train/test имели одинаковую семантику;
3. `?` после снятия пробелов превращается в `NaN`; пропуски обнаружены в `workclass` (2799), `occupation` (2809) и `native-country` (857);
4. точка в конце каждого test-label удаляется;
5. `<=50K` преобразуется в `0`, `>50K` — в `1`;
6. шесть числовых колонок приводятся к целому типу, категориальные остаются строковыми объектами;
7. проверяются допустимые label и точные row counts: 32 561 train + 16 281 test = 48 842;
8. `fnlwgt` сохраняется в реконструированной таблице как sampling weight, но исключается из predictors;
9. `sex` и `race` сохраняются для fairness slice, но исключаются из predictors.

Официальный `adult.test` используется только как held-out test. Из `adult.data` со стратификацией и seed 42 получены 26 048 train и 6513 validation. Preprocessing обучается внутри sklearn `Pipeline` только на train. Избежаны три leakage-ловушки: tuning на test, использование `fnlwgt` как predictor и target encoding вне CV. Target encoding вообще не используется; one-hot encoder обучается внутри pipeline.

## Model & Baseline

Все числа воспроизводятся в `metrics/eval.json` при threshold 0.5:

| Модель | Test ROC-AUC | Test balanced accuracy |
|---|---:|---:|
| Logistic regression | 0.903715 | 0.759757 |
| HistGradientBoostingClassifier | **0.926404** | **0.796426** |

Положительный AUC margin равен **+0.022689**. Основная модель проходит оба floor-критерия: AUC ≥ 0.90 и строго выше собственного logistic baseline. Validation AUC = 0.929259; близость validation/test результата не указывает на подбор по test.

## Explanations

`analysis/explain.py` использует SHAP `TreeExplainer`, а не медленный `KernelExplainer`. Global summary рассчитан на детерминированной подвыборке из 2000 official-test строк; local waterfall построен для test row 0. Артефакты: `analysis/shap_global.png`, `analysis/shap_local.png`, численная сводка — `analysis/shap_values.json`.

Крупнейшие средние абсолютные SHAP-вклады:

1. `marital-status=Married-civ-spouse` — 1.146443;
2. `age` — 0.783156;
3. `capital-gain` — 0.581583;
4. `education-num` — 0.482131;
5. `hours-per-week` — 0.364394.

Это нельзя читать как причинность. Главный фактор — семейный статус, а среди важных факторов есть `relationship` и `hours-per-week`. Они коррелируют с полом, социальным положением и семейной ролью и могут восстанавливать защищённые характеристики даже после удаления `sex` и `race`. Исключение защищённых полей не обеспечивает fairness through unawareness.

## Fairness

Метрики рассчитаны Fairlearn на 16 281 строке неизменённого official test при threshold 0.5. Mitigation не применялся.

### Разрывы по полу

- **Demographic parity difference by sex = 0.163292.** Positive prediction rate для женщин — 0.091681, для мужчин — 0.254972: мужчины получают положительное решение в **2.78 раза** чаще. По этому критерию женщины получают меньше благоприятных решений.
- **Equalized odds difference by sex = 0.053667.** TPR для женщин равен 0.615254 против 0.660319 для мужчин; FPR — 0.027738 против 0.081405. Женщины имеют более низкий TPR, то есть среди фактически положительных случаев модель пропускает большую долю женщин.

Base rate в исторических labels также различается: 0.108836 для женщин и 0.299816 для мужчин. Поэтому demographic parity gap измеряет реальное неравенство решений, но сам по себе не доказывает причинную дискриминацию моделью; labels и данные 1994 года уже несут структурное неравенство.

### Разрывы по расе

- **Demographic parity difference by race = 0.172335.** Максимальный selection rate — 0.264583 для `Asian-Pac-Islander`, минимальный — 0.092249 для `Black`; Black-группа получает положительный прогноз примерно в **2.87 раза** реже.
- **Equalized odds difference by race = 0.176842.** Наибольший наблюдаемый TPR — 0.736842 для `Amer-Indian-Eskimo`, наименьший — 0.560000 для `Other`; TPR для `Black` также низок — 0.569832. Это означает неодинаковую долю найденных фактически положительных случаев.

Некоторые racial slices малы (`Other`: 135, `Amer-Indian-Eskimo`: 159), поэтому крайние оценки имеют повышенную статистическую неопределённость. Разрыв не следует скрывать, но для production-вывода нужны интервалы неопределённости и современные данные.

## Where It Is Weak

- Данные получены из переписи США 1994 года и не репрезентируют современное население, рынок труда или другие страны.
- Исторический target отражает уже существовавшие социально-экономические различия; высокая predictive quality не делает labels нормативно справедливыми.
- `marital-status`, `relationship`, occupation и `hours-per-week` выступают вероятными proxy защищённых атрибутов.
- Threshold 0.5 выбран как прозрачное значение, но не откалиброван под цену ошибок; его изменение меняет balanced accuracy и fairness gaps.
- Малые racial groups дают нестабильные per-group rates.
- SHAP объясняет поведение модели, а не причинные факторы дохода и не обосновывает допустимость решения.
- Fairness mitigation, group calibration и counterfactual-анализ не выполнялись: обязательная версия измеряет исходный вред, но не исправляет его.
- Модель нельзя использовать для кредита, найма, страхования, льгот или других high-risk решений о людях.

## Hardware constraints (16 GB)

Peak resident memory измерена на macOS Apple Silicon командой `/usr/bin/time -l`; значения сохранены в `metrics/memory.json`:

| Этап | Peak RSS |
|---|---:|
| Обучение logistic + GBM | 356.03 MiB |
| SHAP TreeExplainer + графики | 389.81 MiB |
| Полный проход Streamlit-приложения с local SHAP | 407.69 MiB |
| Idle Streamlit server до открытия сессии | 64.17 MiB |

Health endpoint Streamlit вернул `ok`. Максимум менее 0.4 GiB — примерно 2.5% от 16 GiB. Пайплайн комфортно выполняется на Apple Silicon 16 GB только на CPU, без GPU, CUDA и облака.
