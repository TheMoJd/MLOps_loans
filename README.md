---
title: Scoring Credit
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "6.32.0"
python_version: "3.11"
app_file: app/app.py
pinned: false
---

# Credit scoring MLOps pipeline

[![Tests](https://img.shields.io/github/actions/workflow/status/TheMoJd/MLOps_loans/ci-cd.yml?branch=main&label=tests)](https://github.com/TheMoJd/MLOps_loans/actions/workflows/ci-cd.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space-blue)](https://huggingface.co/spaces/TheMoJd/scoring-credit)

A LightGBM model that predicts the probability that a loan applicant defaults, served through a
Gradio app and shipped end to end: experiment tracking, business-driven threshold, ONNX inference,
drift monitoring, Docker, and continuous deployment to Hugging Face Spaces.

**Live demo:** [huggingface.co/spaces/TheMoJd/scoring-credit](https://huggingface.co/spaces/TheMoJd/scoring-credit)

## Results

| | Value |
|---|---|
| Model | LightGBM, tuned with Optuna (50 trials) |
| Holdout ROC AUC | **0.7755** |
| Decision threshold | **0.54**, chosen to minimise a business cost of `10 × FN + FP` |
| Business cost on holdout | 30,941 |
| Features | 244 (application data + bureau, previous loans, installments, POS, credit cards) |
| Inference, single prediction | 3.68 ms (LightGBM) → **0.14 ms** (ONNX Runtime) |

A false negative (a defaulting client who gets the loan) costs ten times a false positive, so the
threshold is optimised on that asymmetric cost rather than left at 0.5.

### Experiment tracking (MLflow)

Four baselines (logistic regression, random forest, XGBoost, LightGBM) compared on cross-validated
AUC and business cost, then the tuned LightGBM against its baseline:

![MLflow runs: optimised LightGBM vs baseline](captures/LightBGM_vs_Optimized.PNG)

### Interpretability (SHAP)

![SHAP summary plot](captures/shap_summary.png)

External credit scores (`EXT_SOURCE_*`) dominate, followed by credit amount and repayment history.
Notebook 05 also explains individual decisions with waterfall plots.

### Monitoring

The production dashboard (`app/monitoring.py`) reads the prediction log and tracks volume, latency
(p95), score distribution and refusal rate:

![Monitoring dashboard](captures/monitoring_dashboard.png)

Data drift is checked with Evidently (Kolmogorov–Smirnov test per feature). Simulated drift on
income, age and external scores is detected, while the unchanged sample is not:

![Reference vs drifted distributions](captures/drift_comparison.png)

Every CI run rebuilds the Evidently HTML reports and publishes them as the
`evidently-drift-reports` artifact of the workflow run.

## Architecture

```
                  ┌──────────────── GitHub Actions ─────────────────┐
 push to main ──▶ │ lint (ruff) · tests (pytest) · drift report     │
                  │ docker build + smoke test · deploy to HF Space  │
                  └─────────────────────────────────────────────────┘

 Browser ──▶ Gradio app (app/app.py, :7860) ──▶ LightGBM or ONNX Runtime ──▶ score + decision
                     │
                     └──▶ logs/predictions.jsonl ──▶ monitoring dashboard (app/monitoring.py, :7861)
```

```
app/          Gradio app, model loading, JSON logging, monitoring dashboard
model/        model.pkl (LightGBM), model_optimized.onnx, config.json (threshold, feature list)
data/         synthetic demo data + the per-feature statistics it is generated from
scripts/      synthetic data generator, Evidently drift reports, model export, sample builder
notebooks/    01 EDA → 02 preprocessing → 03 modeling → 04 Optuna → 05 SHAP
              → 06 MLflow serving → 07 monitoring → 08 inference optimization (profiling, ONNX)
tests/        39 pytest tests: predictions, threshold logic, API, invalid inputs, input shape
```

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m app.app                 # http://localhost:7860
USE_ONNX=true python -m app.app   # same app on ONNX Runtime
python -m app.monitoring          # dashboard on http://localhost:7861
```

With Docker:

```bash
docker build -t scoring-credit .
docker run -p 7860:7860 scoring-credit
```

Development (tests, lint, drift reports, notebooks):

```bash
pip install -r requirements-dev.txt
pre-commit install
pytest
python scripts/drift_report.py    # writes reports/*.html
```

## Data

The model is trained on the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data)
dataset. Its licence does not allow redistribution, so **this repository contains no real client
data**. The demo, the tests and the CI drift report run on synthetic data:

- `data/sample_clients.csv` (200 clients) and `data/reference_data.csv` (1,000 rows) have the exact
  schema the model expects;
- they are generated by `scripts/make_synthetic_data.py`, which draws each feature independently
  from marginal statistics (`data/feature_stats.json`: flag rates and 21 quantiles per feature).

Correlations between features are not preserved, so the synthetic scores illustrate the pipeline,
not the model's real performance. The figures above come from the real holdout set.

To rerun the notebooks, download the Kaggle CSV files into `data/raw/` and run them in order.
Notebooks 02 to 08 read the preprocessed files built by notebook 02, and notebook 06 also needs the
local MLflow tracking store created by notebooks 03 and 04.

## Context

Built in April 2026 as the MLOps project of an OpenClassrooms machine learning path, for the fictional
lender "Prêt à dépenser": deploy a credit scoring model with CI/CD and production monitoring.

## License

[MIT](./LICENSE) © Moetez Jaoued
