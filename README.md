# 🎯 B2B Lead Scoring: ML Model + FastAPI Service

[![CI](https://github.com/vs650vivek/lead-scoring-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/vs650vivek/lead-scoring-ml/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

Predicts which B2B leads are most likely to convert, so SDRs call the right people first. End to end: data generation → feature engineering → model comparison with cross-validation → probability calibration → business evaluation (lift, capture) → a REST API in Docker.

![Lift chart](docs/lift_chart.png)

## Results (held-out test set, 4,000 leads)

| Metric | Value | What it means |
|---|---|---|
| ROC-AUC | **0.79** | Ranks a converting lead above a non-converting one 79% of the time |
| Lift, top 10% | **3.6x** | The top-scored 10% of leads convert 3.6x more often than average |
| Capture, top 30% | **70%** | Calling only the top 30% of leads reaches 70% of all conversions |
| Precision, top 10% | 30% | vs. an 8.3% base conversion rate |
| Brier score | 0.067 | Probabilities are calibrated (isotonic), so "0.30" really means ~30% |

**Model selection:** 5-fold stratified CV compared Logistic Regression (0.805 ± 0.009) with Histogram Gradient Boosting (0.787 ± 0.011). The simpler, more explainable linear model won and was kept. Permutation importance ranks recency of activity, lead source, demo requests, seniority and company size highest. `country` has ~0 importance, which matches the data generator (country has no real effect): a useful sanity check that the model is not learning noise.

> **Data note:** real CRM data is confidential, so `data.py` generates realistic synthetic leads (firmographics, seniority, engagement, ~5% missing values, inconsistent labels). Point `--data` at your own CSV with the same columns to train on real data.

## Quickstart

```bash
git clone https://github.com/vs650vivek/lead-scoring-ml.git
cd lead-scoring-ml
make install          # pip install -e ".[dev]"
make train            # trains, writes artifacts/
make serve            # API on http://localhost:8000/docs
make test
```

Or with Docker (the model is trained during the build):

```bash
docker build -t lead-scoring . && docker run -p 8000:8000 lead-scoring
```

### Score leads

```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{
  "leads": [{
    "lead_id": "L1", "lead_source": "referral", "industry": "saas", "country": "IN",
    "job_level": "vp", "company_employees": 300, "email_verified": true,
    "website_visits_30d": 9, "pages_per_visit": 5, "email_opens_30d": 10,
    "email_clicks_30d": 6, "demo_requested": true, "days_since_last_activity": 1
  }]
}'
# [{"lead_id":"L1","probability":0.89,"grade":"A"}]
```

Grades: **A** ≥ 30% · **B** ≥ 15% · **C** ≥ 7% · **D** below.

## How it works

```mermaid
flowchart LR
    A[Leads CSV / synthetic] --> B[Feature engineering<br/>log size, click rate,<br/>engagement index, recency]
    B --> C[Impute + scale + one-hot]
    C --> D{5-fold CV<br/>LogReg vs HistGB}
    D --> E[Isotonic calibration]
    E --> F[Evaluation<br/>AUC, lift, capture]
    E --> G[model.joblib]
    G --> H[FastAPI /score]
```

- **One sklearn `Pipeline`** holds feature engineering, preprocessing and the model, so training and serving run identical transformations (no training/serving skew).
- **Messy input is handled**: unseen categories, `None`, `"  SAAS "` casing, missing numbers.
- **Business metrics** (`evaluate.py`): decile lift table, precision@k and cumulative capture, which tell sales teams more than accuracy does.
- **Optional MLflow tracking**: `pip install -e ".[mlflow]"` and set `MLFLOW_TRACKING_URI`.
- **CI** runs lint, tests (including an API test) and a full training run on every push, uploading the model artifacts.

## Project structure

```
src/lead_scoring/
├── data.py       # synthetic lead generator (deterministic by seed)
├── features.py   # feature engineering + preprocessing pipeline
├── train.py      # CV model comparison, calibration, artifacts, MLflow hook
├── evaluate.py   # ROC/PR-AUC, Brier, lift table, precision@k
└── api.py        # FastAPI service (/health, /score)
scripts/plot_lift.py   # renders docs/lift_chart.png
tests/                 # pytest: data, features, training quality gate, API
```

---

Built by **[Vivek Verma](https://www.linkedin.com/in/vivek-verma-22567697/)**, Senior Data Engineer · [Portfolio](https://vs650vivek.github.io)

License: MIT
