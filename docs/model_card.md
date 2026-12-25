# Model card: telecom churn risk model

## Model details

- **Type:** XGBoost gradient-boosted trees (binary classifier), inside a scikit-learn pipeline that cleans, engineers features, imputes and scales.
- **Settings (chosen by 3-fold randomised search on PR-AUC):** 600 trees, max depth 5, learning rate 0.02, subsample 0.85, column sample 0.5, min child weight 5. No class weighting or resampling.
- **Inputs:** 76 features built from 56 raw columns (usage, billing, customer care, handset, demographics, marketing). Three retention-team columns are excluded on purpose (see Leakage below).
- **Output:** probability that a customer leaves within the dataset's churn window.
- **Author:** Nnaemeka Atueyi. Originally built for a university machine learning module and extended for this portfolio.

## Intended use

- **For:** ranking existing customers by churn risk once a month so a retention team can decide whom to contact and how.
- **Users:** retention, CRM and analytics teams, with a person able to overrule any score.
- **Not for:** decisions about credit, pricing for individuals, or anything that denies a service. Not for real-time use without re-checking speed and calibration. Not for any company's customers without retraining on that company's data.

## Training and evaluation data

- **Source:** Cell2Cell telecom churn dataset (public, Kaggle). 51,047 labelled customers; 20,000 unlabelled holdout customers.
- **Split:** stratified 80/20. 40,837 for training (with 5-fold cross-validation), 10,210 locked away and used once for the final test.
- **Known bias:** the dataset was built with extra leavers. Its churn rate is 28.8%; the source company's real monthly rate was about 2 to 4%.

## Performance

| Metric | Cross-validation (train) | Test |
|---|---|---|
| PR-AUC (main metric; random = 0.288) | 0.464 ± 0.014 | 0.461 (95% CI 0.443 to 0.480) |
| ROC-AUC | 0.682 ± 0.010 | 0.679 (95% CI 0.667 to 0.690) |
| Brier score (dummy = 0.205) | 0.187 | 0.188 |
| Lift in riskiest 10% / 20% | | 1.95 / 1.70 |

At the profit-maximising cut-off of 0.23 the model contacts about 66% of customers and catches about 82% of leavers (out-of-fold). The right cut-off depends on offer cost and success rate; see the sensitivity table in notebook section 5.3.

## Explainability

Per-customer reasons come from exact TreeSHAP values computed by XGBoost. The strongest drivers are handset age, months in service, change in minutes and revenue per minute. These describe what the model uses, not what causes churn.

## Fairness

Checked on the test set by age band, income group and marital status (recall, false-positive rate and contact rate, with 95% Wilson intervals).

| Finding | Detail |
|---|---|
| Age 65+ under-reached | Recall 67.1% vs 84.8% for ages 35 to 49 (ratio 0.79, below the four-fifths line). Small group (n = 347). |
| Value rule widens the age gap | Contacts 21.3% of 65+ vs 48.7% of 18 to 34, because older customers spend less. |
| Income, marital status | No large gaps with the risk rule (ratios 0.91 to 0.97). The value rule contacts married households less (ratio 0.79). |
| Not testable | The data has no gender, ethnicity, disability or religion. |

**Mitigations recommended:** a minimum contact rate per age band, a non-price action for low-spend groups, and monthly fairness monitoring.

## Leakage

`RetentionCalls`, `RetentionOffersAccepted` and `MadeCallToRetentionTeam` may be recorded after a customer has decided to leave. With them added back, PR-AUC rose by only 0.0017 (SD 0.0047 across folds), so the model leaves them out and uses only what is known early enough to act on.

## Limits

- Probabilities are calibrated to the dataset's 28.8% churn rate. Apply a prior correction to a company's real rate before using them for money decisions.
- Profit figures rest on assumed numbers ($30 offer, 30% success, 12 months, 60% margin) and should be replaced by results from a randomised trial.
- No contract end dates; the month 11 churn peak is likely contract-related but unconfirmed.
- A risk model says who may leave, not who will respond to an offer. Uplift modelling would answer that.
- The data is historical; drift checks (PSI) must run before each scoring cycle.
