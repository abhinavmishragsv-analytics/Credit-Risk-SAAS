# CreditRiskSaaS

An end-to-end credit risk scoring pipeline that predicts loan default probability and generates human-readable, explainable advisories for each applicant.

## Overview

This project combines a gradient-boosted classification model with SHAP-based explainability and an LLM advisory layer to turn a raw risk score into an actionable, analyst-style recommendation.

**Pipeline:**
1. **Model** — XGBoost classifier trained on loan applicant features (interest rate, sub-grade, DTI, loan-to-income, revolving utilization, term, etc.) to predict probability of default.
2. **Explainability** — SHAP values decompose each prediction into per-feature risk contributions (waterfall, beeswarm, and importance plots).
3. **Advisory Layer** — SHAP output is passed to an LLM, which produces a structured JSON advisory (recommendation, summary, primary concern, action steps, monitoring flags) grounded in the actual feature values driving the score.
4. **API** — (in progress) FastAPI `/predict` endpoint wrapping the full pipeline for SaaS deployment.

## Project Structure

```
backend/
└── ml/
    ├── artifacts/
    │   ├── xgb_model.pkl              # trained model (latest)
    │   ├── xgb_model_v2.pkl
    │   ├── xgb_model_v3.pkl
    │   ├── feature_cols.pkl           # feature set used for training
    │   ├── feature_cols_v2.pkl
    │   ├── feature_cols_v3.pkl
    │   ├── best_threshold.pkl         # classification threshold
    │   ├── best_threshold_v2.pkl
    │   ├── best_threshold_v3.pkl
    │   ├── shap_explainer.pkl         # fitted SHAP explainer
    │   ├── shap_expected_value.pkl    # SHAP base value
    │   ├── shap_importance.png
    │   ├── shap_beeswarm.png
    │   └── shap_waterfall_sample.png
    └── notebooks/
        └── (training + SHAP + advisory notebooks)
```

## Setup

```bash
git clone <repo-url>
cd creditrisksaas
pip install -r requirements.txt
```

Key dependencies: `xgboost`, `scikit-learn`, `shap`, `joblib`, `pandas`, `anthropic`, `fastapi` (once the API layer lands).

Set your Anthropic API key as an environment variable (never commit it):

```bash
export ANTHROPIC_API_KEY="your-key-here"
```

## Usage

1. Train / load the model and save artifacts to `backend/ml/artifacts/`.
2. Run SHAP explainability on a customer record to get per-feature risk contributions.
3. Call `generate_credit_advisory()` with the SHAP output to get a structured JSON advisory:

```json
{
  "recommendation": "REDUCE_LIMIT",
  "summary": "...",
  "primary_concern": "...",
  "action_steps": ["...", "...", "..."],
  "monitoring_flags": ["...", "..."]
}
```

## Roadmap

- [x] Train XGBoost default-risk model
- [x] SHAP explainability (waterfall, beeswarm, importance)
- [x] LLM-generated credit advisories
- [ ] FastAPI `/predict` endpoint
- [ ] Authentication + rate limiting
- [ ] Frontend dashboard
- [ ] Model monitoring / drift detection

## Notes

- Model artifacts are versioned (`_v2`, `_v3`) as the feature set and training data evolved — `xgb_model.pkl` (no suffix) is the version currently used by the advisory pipeline.
- SHAP explainer and plots are precomputed and stored alongside the model to avoid recomputing on every API call.
