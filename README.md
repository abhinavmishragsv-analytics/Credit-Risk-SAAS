# CreditRiskSaaS

An end-to-end credit risk scoring pipeline that predicts loan default probability and generates explainable, auditable advisories for each applicant — no external LLM required.

## Overview

This project combines a gradient-boosted classification model with SHAP-based explainability and a deterministic, rule-based advisory layer to turn a raw risk score into an actionable, analyst-style recommendation.

**Pipeline:**
1. **Data prep** — clean the raw loan dataset, drop leakage/high-null columns, encode categoricals, engineer features (`loan_to_income`, `installment_to_income`, `log_annual_inc`, delinquency/utilization flags, etc.).
2. **Model** — XGBoost classifier trained to predict probability of default, with class imbalance handled via `scale_pos_weight` and an F1-optimized decision threshold. Three iterations (`v1`/`v2`/`v3`) explore feature sets and regularization.
3. **Explainability** — SHAP values decompose each prediction into per-feature risk contributions (waterfall, beeswarm, and importance plots).
4. **Advisory Layer** — SHAP output is passed to a deterministic rule engine (`advisory.py`), which produces a structured JSON advisory (recommendation, summary, primary concern, action steps, monitoring flags) grounded in the actual feature values driving the score. No API calls, no non-determinism.
5. **API** — (in progress) FastAPI `/predict` endpoint wrapping the full pipeline for SaaS deployment.

## Why rule-based advisories instead of an LLM?

For a credit-decisioning product, the `recommendation` field needs to be deterministic and defensible under regulatory review — the same input should always produce the same decision, and the reasoning needs to be traceable to an explicit rule rather than a generated sentence. `advisory.py` implements this as:

- A decision-band function that maps `risk_score` against the model's own tuned `best_threshold` to one of `REJECT / REDUCE_LIMIT / MANUAL_REVIEW / APPROVE_WITH_CONDITIONS / APPROVE`
- A human-readable label/explanation lookup (`FEATURE_INFO`) for translating raw feature names into plain-English risk factors
- Template-based summary, action steps, and monitoring flags built from the top SHAP-ranked drivers and mitigators

No API key, no network dependency, no per-prediction cost, and no risk of customer financial data leaving your infrastructure. If you later want more natural-sounding narrative text, an LLM can be reintroduced *only* for the free-text fields (`summary`, `action_steps`) while the `recommendation` itself stays rule-based.

## Project Structure

```
backend/
└── ml/
    ├── loan.csv                       # raw dataset
    ├── loan_processed.csv             # cleaned + feature-engineered dataset
    ├── advisory.py                    # rule-based advisory engine
    ├── artifacts/
    │   ├── xgb_model.pkl               # trained model (latest / v1)
    │   ├── xgb_model_v2.pkl
    │   ├── xgb_model_v3.pkl
    │   ├── feature_cols.pkl            # feature set used for training
    │   ├── feature_cols_v2.pkl
    │   ├── feature_cols_v3.pkl
    │   ├── best_threshold.pkl          # F1-optimized classification threshold
    │   ├── best_threshold_v2.pkl
    │   ├── best_threshold_v3.pkl
    │   ├── shap_explainer.pkl          # fitted SHAP TreeExplainer
    │   ├── shap_expected_value.pkl     # SHAP base value
    │   ├── shap_importance.png
    │   ├── shap_beeswarm.png
    │   ├── shap_waterfall_sample.png
    │   └── threshold_vs_f1.png
    └── notebooks/
        └── (training + SHAP + advisory notebooks)
```

## Setup

```bash
git clone <repo-url>
cd creditrisksaas
pip install -r requirements.txt
```

Key dependencies: `xgboost`, `scikit-learn`, `shap`, `joblib`, `pandas`, `numpy`, `matplotlib`, `fastapi` (once the API layer lands).

No API keys are required for the advisory layer.

## Usage

1. **Prepare data**: run the data-cleaning + feature engineering script to produce `loan_processed.csv`.
2. **Train**: fit the XGBoost model, tune the decision threshold via F1 on the default class, and save artifacts to `backend/ml/artifacts/`.
3. **Explain**: compute SHAP values for a customer record to get per-feature risk contributions.
4. **Advise**: call `generate_credit_advisory()` from `advisory.py` with the SHAP output to get a structured JSON advisory:

```python
from advisory import generate_credit_advisory

advisory, shap_df = generate_credit_advisory(
    customer_row=customer,
    shap_vals=customer_shap,
    feature_names=feat_cols,
    risk_score=risk_score,
    expected_value=explainer.expected_value,
    best_threshold=best_threshold,
)
```

```json
{
  "recommendation": "REDUCE_LIMIT",
  "summary": "...",
  "primary_concern": "...",
  "action_steps": ["...", "...", "..."],
  "monitoring_flags": ["...", "..."]
}
```

## Model Versions

| Version | Features dropped | Notes |
|---|---|---|
| v1 | — | Baseline XGBoost, `n_estimators=300` |
| v2 | `int_rate`, `installment`, `annual_inc` | Removed features redundant with `sub_grade` / `log_annual_inc`; longer training with early stopping |
| v3 | + `sub_grade`, `loan_amnt` | Adds `acc_utilization`, `recent_delinq`, `delinq_burden`, `revol_pressure` engineered features |

## Roadmap

- [x] Train XGBoost default-risk model (v1–v3)
- [x] SHAP explainability (waterfall, beeswarm, importance)
- [x] Deterministic rule-based credit advisories
- [ ] FastAPI `/predict` endpoint
- [ ] Authentication + rate limiting
- [ ] Frontend dashboard
- [ ] Model monitoring / drift detection

## Notes

- Model artifacts are versioned (`_v2`, `_v3`) as the feature set and training data evolved — pick the version your API endpoint should serve and keep its matching `feature_cols` / `best_threshold` / SHAP explainer in sync.
- SHAP explainer and plots are precomputed and stored alongside the model to avoid recomputing on every API call.
- `advisory.py`'s `FEATURE_INFO` dictionary should be extended whenever new engineered features are added to v2/v3, so the plain-English labels stay accurate.

## License

Add your license here.
