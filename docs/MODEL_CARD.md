# Model card: FraudSense risk model

| | |
|---|---|
| Version | `1.0.0+xgboost_shallow.e1f21ae4` (from `models/model_meta.json`) |
| Type | XGBoost gradient-boosted trees, binary classification (`max_depth=3`, 300 trees, learning rate 0.05) |
| Output | Fraud probability → risk score 0–100 → Low / Medium / High |
| Training data | Synthetic corporate payments, Jan–Apr 2026: 44,473 payments, 453 fraudulent (1.02%) |
| Validation data | May 2026: 11,162 payments, 136 fraudulent (model selection and thresholds) |
| Test data | June 2026: 11,633 payments, 187 fraudulent (reported once) |

## Intended use

A demonstration of prioritising corporate payments for **human review**. It is not intended to block
payments, make decisions about customers, or be used on real data.

## Inputs

21 engineered features built from a payment and the same customer's earlier payments: amount and
amount relative to history, time of day, channel and channel familiarity, customer and beneficiary
account age, beneficiary novelty, and short- and long-window payment counts. No personal attributes
(name, age, gender, location, ethnicity) exist in the data or the model.

## Thresholds

| Level | Probability | Policy (validation month) |
|---|---|---|
| High | ≥ 0.2421 | highest-recall threshold with precision ≥ 0.90 |
| Medium | ≥ 0.0396 | highest threshold with recall ≥ 0.95 |

## Test results (June 2026)

PR-AUC 0.965 · ROC-AUC 0.999 · Brier 0.0023

| Policy | Precision | Recall | Alerts |
|---|---|---|---|
| High | 0.939 | 0.898 | 179 |
| Medium or High | 0.678 | 0.968 | 267 |

| Scenario | Recall (Medium+) |
|---|---|
| Account takeover | 94/94 |
| New-account layering | 39/39 |
| Payment diversion | 40/41 |
| Low-and-slow | 8/13 |

## Limitations and risks

- Synthetic patterns are cleaner than real fraud, so these metrics overstate real-world performance.
- Weak on fraud that looks ordinary (low-and-slow); it needs signals the data does not have.
- New customers have little history; amount-vs-history features are missing for their first 5 payments.
- Behaviour shifts (new channels, seasonal peaks) degrade performance; PSI drift monitoring is included,
  but retraining is manual.
- Explanations describe the model's reasoning, not proof of fraud. Reviewers must verify.

## Fairness note

The model uses only transactional behaviour of corporate accounts. Before any real use it would still
need checks for indirect bias, for example whether young businesses or particular industries
receive disproportionately many false alerts. The per-industry false-positive rate is a planned
addition to the performance page.
