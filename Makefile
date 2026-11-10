PYTHON ?= python3
VENV := .venv
VENV_PYTHON := $(VENV)/bin/python
VENV_PIP := $(VENV)/bin/pip
MPLCONFIGDIR := .cache/matplotlib

.PHONY: build data train explain fairness test eval dashboard clean

build:
	$(PYTHON) -c "import sys; assert sys.version_info >= (3, 10), 'Требуется Python 3.10+'"
	$(PYTHON) -m venv $(VENV)
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -r requirements.txt

data:
	$(VENV_PYTHON) data/load.py --download

train: data
	$(VENV_PYTHON) model/train.py

explain: train
	mkdir -p $(MPLCONFIGDIR)
	MPLCONFIGDIR=$(MPLCONFIGDIR) $(VENV_PYTHON) analysis/explain.py

fairness: train
	$(VENV_PYTHON) analysis/fairness.py

test:
	$(VENV_PYTHON) -m pytest -q

eval: data
	$(VENV_PYTHON) model/train.py
	mkdir -p $(MPLCONFIGDIR)
	MPLCONFIGDIR=$(MPLCONFIGDIR) $(VENV_PYTHON) analysis/explain.py
	$(VENV_PYTHON) analysis/fairness.py
	$(VENV_PYTHON) -m pytest -q
	@$(VENV_PYTHON) -c "import json; m=json.load(open('metrics/eval.json')); assert m['gbm_auc'] >= 0.90 and m['gbm_auc'] > m['logistic_auc']; f=json.load(open('metrics/fairness.json')); assert len([k for k in f if 'difference' in k.lower()]) >= 2; print('PASS: AUC floor и fairness gaps воспроизводятся')"

dashboard:
	mkdir -p $(MPLCONFIGDIR)
	MPLCONFIGDIR=$(MPLCONFIGDIR) $(VENV_PYTHON) -m streamlit run dashboard/app.py

clean:
	rm -f data/processed.csv model/model.pkl model/test_predictions.csv
	rm -f analysis/shap_global.png analysis/shap_local.png analysis/shap_values.json
	rm -f metrics/eval.json metrics/fairness.json
	rm -rf .pytest_cache .cache data/__pycache__ model/__pycache__ analysis/__pycache__ dashboard/__pycache__ tests/__pycache__
	@echo "Генерируемые артефакты удалены"
