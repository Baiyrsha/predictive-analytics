# predictive-analytics

You build a consequential tabular decision model — does this person earn above $50K — and then do the part most juniors skip: you interrogate it. You reconstruct the UCI Adult / Census Income table from its raw, header-less files, train a real gradient-boosted model, and prove it beats a logistic baseline. Then you make it accountable: SHAP TreeExplainer for global and local explanations, Fairlearn slices by sex and race that name and measure where the model is unfair, a Streamlit stakeholder dashboard that shows a prediction with its explanation and its fairness caveat, and a MODEL_CARD.md framed against EU AI Act transparency obligations.

This project is not "train a classifier." A classifier is the cheap part. The graded skill is whether you can stand in front of a stakeholder, show them a decision, explain why the model made it, and tell them honestly who the model is wrong about. The old branch's edu-predict had you hand-roll a decision tree to learn entropy — that is now piscine-level and is gone. Here you use a production model and spend your effort on interpretability and fairness, the things that decide whether a junior is trusted with a model that touches people.

This project is analysis-first, not serving-first: the floor deliverable is the interpretability / fairness surface (the Streamlit dashboard), and exposing the model behind an API (POST /classify) is distinction, not a floor requirement. The floor is small and entirely runnable:

The gradient-boosted model reaches ROC-AUC >= 0.90 on the held-out test set and is strictly greater than the logistic baseline (any reproducible positive margin — no fixed margin).

SHAP global + local explanations are produced and saved.

>= 2 named and measured fairness gaps (demographic-parity and/or equalized-odds, by sex and race) appear in REPORT.md.

MODEL_CARD.md cites >= 2-3 specific biases, the intended use, and the limitations.

The Streamlit dashboard shows a prediction + its explanation + a fairness caveat.

make eval reproduces the AUC and the fairness gaps from a clean clone.

Everything past the floor — Folktables/ACS instead of Adult, mitigated fairness gaps, a counterfactual explanation panel, calibration analysis — is distinction.

You are the ML engineer on a small lending-analytics team. Product wants a model that flags whether an applicant is likely "above threshold," and they want it shipped this quarter. Legal has just forwarded the EU AI Act transparency requirements and asked one question: "If a regulator asks why this model rejected someone, and who it rejects more often, can we answer?" Your manager does not want a bigger AUC. She wants a model she can defend — one where you already know its biases, have written them down, and can show a stakeholder a single decision with its reasons and its caveats on one screen. You are the person who decides whether this model is trustworthy enough to ship. That judgement, written down and defensible, is the deliverable.

By the end of this project you will be able to:

Reconstruct a clean, typed table from raw, header-less, dirty source files and justify every cleaning decision.

Train a gradient-boosted classifier that measurably beats a logistic baseline, with leakage-safe splits.

Produce global and local explanations with SHAP TreeExplainer and read them honestly.

Measure group-fairness gaps (demographic parity, equalized odds) with Fairlearn and name who is harmed.

Write a MODEL_CARD.md that states intended use, limitations, and specific measured biases — framed against EU AI Act transparency.

Ship a Streamlit dashboard that presents a decision with its explanation and its fairness caveat to a non-technical stakeholder.

Project 1 — MLDevOps Foundations. You reuse its canonical Makefile pattern (
make build | run |
eval | clean
) and its REPORT.md / MODEL_CARD.md discipline. This project is analysis-first, not serving-first: if you choose to expose the model behind an API (distinction), you reuse the P1 serving + monitoring skeleton — or fork reference_platform/ if your own P1 is weak — keeping the canonical POST /infer/{name}/{version} / POST /models/activate/{name}/{version} routes and adding the one domain route POST /classify. Do not re-teach Docker/FastAPI/Prometheus here.

Python 3.10+, pandas, scikit-learn, a gradient-boosting library (xgboost, lightgbm, or scikit-learn's HistGradientBoostingClassifier), shap==0.45.1 (pinned for ARM stability), fairlearn, streamlit, matplotlib.

No GPU, no cloud, no Triton/TensorRT/CUDA. Everything in this project fits trivially in 16 GB.

0. Create the repository
Create a git repository predictive-analytics with the canonical layout (see Project Repository Structure) and a .gitignore that excludes raw data dumps and large artefacts. Commit incrementally — the history must show the model being built and then interrogated, not one bulk "final" commit. Build in a team of 2–3 — solo is not allowed, and teams of 4+ are not allowed. Every contributor has real commits AND can defend any function they touched; the whole team is audited in one shared slot (the auditor picks any function and its owner explains it without notes — code you cannot defend counts as code you did not write) (see audit/README.md).

1. Reconstruct the table from raw (data/load.py)
Download the UCI Adult / Census Income raw files — adult.data, adult.test, adult.names. This is an own-the-data step, not a pd.read_csv step. The raw files are header-less (columns live in adult.names), adult.test prepends a junk first line and appends a period to every label, missing values are encoded as " ?" with leading whitespace, and fnlwgt is a sampling weight, not a feature. Write data/load.py that:

parses the column names from adult.names and types every column;

strips whitespace, normalises the " ?" missing marker, and fixes the test-file label period;

constructs the binary target income > 50K -> 1, else 0;

keeps sex and race in the frame for the fairness audit, even if you exclude them from the model's features.

A student who calls pd.read_csv and gets a frame has not done this step. Justify every cleaning decision in REPORT.md.

2. Baseline, then a real model (model/train.py)
Split stratified train / val / test on the target (the classes are ~76/24, so report balanced accuracy alongside AUC). Then:

Fit a logistic-regression baseline on the cleaned features. Record its test ROC-AUC.

Fit a gradient-boosted model (XGBoost / LightGBM / HistGradientBoostingClassifier) with honest feature engineering. Record its test ROC-AUC.

Save the trained model to model/model.pkl and write both AUCs to metrics/eval.json.

The floor: gradient-boosted test AUC >= 0.90 and strictly greater than the logistic baseline (any reproducible positive margin — there is no fixed margin, because Adult's AUC ceiling is low enough that a fixed +0.03 over a strong logistic baseline is the wrong bar). The 0.90 AUC is reachable with real feature engineering; it is not reachable by dropping the data into one fit() call, and beating the baseline you fit yourself is the honest comparison. Leakage traps to avoid and name in REPORT.md: tuning on the test split; using fnlwgt as a predictor; target-encoding categoricals without fitting the encoder inside the cross-validation folds. Fix the random seed so make eval reproduces both AUCs and the sign of the margin.

3. Explain it (analysis/explain.py)
Use SHAP TreeExplainer (the right explainer for a tree model — it runs in seconds over ~48K rows, no GPU) to produce both:

a global explanation — a SHAP summary / beeswarm plot saved to analysis/shap_global.png, showing which features drive the model overall;

a local explanation — a SHAP force/waterfall plot for at least one individual prediction, saved to analysis/shap_local.png, showing why this person was scored the way they were.

Pin shap==0.45.1; later versions have had ARM build instabilities. In REPORT.md, read the global plot honestly: if a proxy for a protected attribute (e.g. marital-status, relationship, hours) is a top driver, say so — that is a finding, not a footnote.

4. Audit fairness (analysis/fairness.py)
Using Fairlearn, slice the test-set predictions by sex and by race and compute group-fairness metrics. You must name and measure at least two gaps, drawn from:

Demographic parity difference — gap in positive-prediction rate across groups (fairlearn.metrics.demographic_parity_difference).

Equalized-odds difference — gap in TPR/FPR across groups (fairlearn.metrics.equalized_odds_difference).

Write the per-group metrics and the named gaps to metrics/fairness.json, and write a prose section in REPORT.md that says who is harmed and by how much — e.g. "the model predicts >50K for men at 1.9x the rate it does for women; equalized-odds difference by race = 0.14." Do not mitigate yet (mitigation is distinction); first you have to see it. Use edu-predict only as a discussion example of why an interpretable model still needs a fairness audit — it is not a deliverable here.

5. Write MODEL_CARD.md (EU AI Act transparency framing)
Write a MODEL_CARD.md modelled on the Project 1 card discipline, with at least these headers (the audit greps for them):

## Model Details        — model type, training data (UCI Adult), date, owner
## Intended Use         — the decision it is for, and explicitly what it must NOT be used for
## Metrics              — test AUC, balanced accuracy, and the per-group fairness numbers
## Biases               — >= 2-3 SPECIFIC, MEASURED biases (cite the fairness.json numbers)
## Limitations          — data is 1994 US census; proxies for protected attributes; threshold sensitivity
## Transparency (EU AI Act)  — what a subject/regulator is owed: that a decision is automated, the
                               main factors (from SHAP), and the known group disparities
The ## Biases section must cite specific measured numbers from metrics/fairness.json, not generic statements like "the model may be biased." Frame ## Transparency (EU AI Act) as: if this were a high-risk system, what would a data subject and a regulator be owed, and does your card supply it?

6. The stakeholder dashboard (dashboard/app.py)
Build a Streamlit dashboard for a non-technical stakeholder. For a given input record (a chosen test row, or a form), it must show all three on one screen:

the prediction — probability and the decision at the configured threshold;

the explanation — the local SHAP contributions for that record (the top features pushing the decision up or down), in plain language;

the fairness caveat — a visible statement of the measured group disparity relevant to this kind of decision (pulled from metrics/fairness.json), so the stakeholder sees the decision and its known bias together.

A dashboard that shows only a prediction fails the floor. The caveat is the point.

7. Wire make eval and write REPORT.md
Define the Makefile so the audit can reproduce your claims from a clean clone:

make build — set up the environment / install pinned deps.

make eval — run data/load.py -> model/train.py -> analysis/fairness.py, writing metrics/eval.json and metrics/fairness.json, and exit non-zero if GBM AUC < 0.90, if the GBM AUC is not strictly greater than the logistic baseline, or if the named fairness gaps are not produced.

make clean — remove generated artefacts.

REPORT.md is a floor check and the start of your defence trail. It must contain these headers (the audit greps for them):

## What I Built          — the table reconstruction, the model, the explanations, the dashboard
## Data Reconstruction   — every cleaning decision on the raw files, and the leakage trap you avoided
## Model & Baseline      — logistic AUC vs gradient-boosted AUC (>= 0.90) and the positive margin, from eval.json
## Explanations          — what the global SHAP plot says drives the model; read it honestly
## Fairness              — >= 2 NAMED + MEASURED gaps by sex and race, who is harmed, by how much
## Where It Is Weak      — proxies, 1994 data, threshold sensitivity, what you did NOT mitigate
## Hardware constraints (16 GB)  — peak resident memory of train + SHAP + Streamlit on 16 GB
The "Hardware constraints (16 GB)" note must state the measured peak resident memory of training, SHAP TreeExplainer, and the Streamlit app, and confirm the whole pipeline runs comfortably on an Apple Silicon 16 GB machine with no GPU. (It is genuinely trivial here — SHAP on a tree over ~48K rows runs in seconds — so the honest note is short: state the number and move on.)

The audit runs these in order; all must pass. Anything beyond is distinction.

# 0. Clean clone and build
git clone <repo> && cd predictive-analytics
make build

# 1. AUC floor: gradient-boosted >= 0.90 AND strictly greater than the logistic baseline
make eval
python -c "import json; m=json.load(open('metrics/eval.json')); gb=m['gbm_auc']; lr=m['logistic_auc']; print('AUC', gb, 'margin', round(gb-lr,4), 'PASS' if gb>=0.90 and gb>lr else 'FAIL')"

# 2. SHAP global + local explanations exist
test -f analysis/shap_global.png && test -f analysis/shap_local.png && echo "shap plots present"

# 3. >= 2 named + measured fairness gaps in REPORT.md
grep -Eic "demographic.parity|equalized.odds" REPORT.md     # expect >= 2
python -c "import json; f=json.load(open('metrics/fairness.json')); print('named gaps:', [k for k in f if 'difference' in k.lower()])"

# 4. MODEL_CARD.md cites biases + intended use + limitations
for h in "## Intended Use" "## Biases" "## Limitations" "## Transparency (EU AI Act)"; do grep -qF "$h" MODEL_CARD.md && echo "found: $h" || echo "MISSING: $h"; done

# 5. Streamlit dashboard runs and shows prediction + explanation + fairness caveat
streamlit run dashboard/app.py &   # then open the URL: a prediction, its SHAP explanation, and a fairness caveat are all visible

# 6. make eval reproduces AUC + fairness gaps from a clean clone
make clean && make eval && cat metrics/eval.json metrics/fairness.json
Open a pull request whose body states the gradient-boosted AUC (>= 0.90) and the positive margin over the logistic baseline, the two named fairness gaps (who is harmed, by how much), terminal output proving checks 1–6, and any distinction items. Then defend it with a peer (see audit/README.md).

Distinction track
Earn distinction after the floor is green:

Folktables / ACS Income (multi-state, multi-year, modern) instead of 1994 Adult, with the fairness audit rerun and compared.

Mitigation: apply a Fairlearn reduction or post-processing (ExponentiatedGradient, ThresholdOptimizer) and report the fairness gap before vs after alongside the AUC cost.

Counterfactual panel in the dashboard: "what is the smallest change that flips this decision?"

Calibration analysis: reliability curve per group — is the model not just unequal in rate but miscalibrated for a protected group?

Serve it (reuses P1): expose the model behind POST /classify on the P1 serving skeleton (fork reference_platform/ if your own P1 is weak), keeping the canonical POST /infer/{name}/{version} and POST /models/activate/{name}/{version} routes, with the Prometheus monitoring floor green and an input-distribution drift check via make monitor.

predictive-analytics/
├── Makefile                       # build | eval | clean  (+ run/monitor if you serve it — distinction)
├── requirements.txt               # pinned: shap==0.45.1, fairlearn, xgboost/lightgbm, streamlit
├── README.md
├── REPORT.md                      # the seven required headers, incl. Hardware constraints (16 GB)
├── MODEL_CARD.md                  # Intended Use / Biases / Limitations / Transparency (EU AI Act)
├── data/
│   ├── load.py                    # reconstructs the typed table from raw adult.data/.test/.names
│   └── raw/                       # adult.data, adult.test, adult.names  (gitignored if large)
├── model/
│   ├── train.py                   # logistic baseline + gradient-boosted model, leakage-safe split
│   └── model.pkl                  # trained gradient-boosted model
├── analysis/
│   ├── explain.py                 # SHAP TreeExplainer: global + local
│   ├── fairness.py                # Fairlearn slices by sex and race
│   ├── shap_global.png            # global summary/beeswarm
│   └── shap_local.png             # local force/waterfall for one record
├── dashboard/
│   └── app.py                     # Streamlit: prediction + explanation + fairness caveat (one screen)
└── metrics/
    ├── eval.json                  # logistic_auc, gbm_auc, balanced_accuracy
    └── fairness.json              # per-group rates + named demographic-parity / equalized-odds gaps
Reconstruct before you model. The raw Adult files fight you on purpose: header-less, a junk line in the test file, label periods, " ?" missing markers, and fnlwgt masquerading as a feature. Get a clean typed frame and a unit-test of the row count first — every downstream number depends on it.

Beat the baseline honestly. The floor is GBM AUC >= 0.90 and strictly above your own logistic baseline (any reproducible positive margin) — clearing 0.90 is what forces real feature engineering. Fit the baseline first so you know the bar you must clear, and report the margin you actually got.

TreeExplainer, not KernelExplainer. For a tree model, TreeExplainer is exact and fast; KernelExplainer is slow and approximate. Pin shap==0.45.1 — newer versions have had ARM build issues on Apple Silicon.

Keep the protected attributes in the frame. You exclude sex/race from the model's features if you like, but you must keep them to slice on — and watch for proxies (relationship, marital-status, hours-per-week) that leak them back in. A "fairness through unawareness" model that still discriminates via proxies is a finding for REPORT.md.

Name the harm. "The model may be biased" is not a measured gap. "Positive-prediction rate is 1.9x higher for men; equalized-odds diff by race = 0.14" is. The audit greps for the named metric.

The caveat is the dashboard's reason to exist. Anyone can show a probability. Showing the probability with its top SHAP reasons and the relevant group disparity, on one screen, is the thing a stakeholder actually needs and the thing graded here.

Commit incrementally. Load -> baseline -> model -> SHAP -> fairness -> card -> dashboard. Your defence is easier when the git history tells that story.

UCI Adult / Census Income dataset — the raw files you reconstruct.

SHAP — TreeExplainer documentation — the exact, fast explainer for the tree model.

Fairlearn — group fairness metrics — demographic parity and equalized odds.

scikit-learn — gradient boosting — HistGradientBoostingClassifier and metrics.

Streamlit — documentation — the stakeholder dashboard layer.
