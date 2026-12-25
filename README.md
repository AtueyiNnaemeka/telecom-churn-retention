# Telecom churn: who will leave, and is it worth calling them?

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AtueyiNnaemeka/telecom-churn-retention/blob/main/notebooks/churn_analysis.ipynb)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://churn-risk-explorer.streamlit.app)
[![CI](https://github.com/AtueyiNnaemeka/telecom-churn-retention/actions/workflows/ci.yml/badge.svg)](https://github.com/AtueyiNnaemeka/telecom-churn-retention/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![XGBoost](https://img.shields.io/badge/model-XGBoost-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

An end-to-end machine learning project on 51,047 real telecom customers (the Cell2Cell dataset). It predicts who is likely to leave, explains why, groups customers by behaviour, and turns the scores into a contact plan with a cost, an owner and a fairness check.

The goal was not the highest possible score. It was a model a retention team could trust and act on.

![Expected retention profit by share of customers contacted](reports/figures/fig14_profit_curve.png)

*Expected profit per 1,000 customers as more of them are contacted, riskiest first. The best cut-off (blue dot) earns about 4 times more than the default 0.5 cut-off. If only 15% of offers work (grey), contacting more than about 20% of customers loses money.*

## Try it

**Live demo: [churn-risk-explorer.streamlit.app](https://churn-risk-explorer.streamlit.app)** Pick a customer, change their usage or handset age, and see:

- their churn risk and how it compares with other customers
- the top reasons behind the score (SHAP)
- their segment and the suggested retention action
- whether an offer pays, with your own offer cost, success rate and **real churn rate** (the demo corrects the probability for you)
- a what-if curve: how risk moves as one thing changes

## The answer in brief

| Question | Finding |
|---|---|
| What is linked to churn? | Old handsets, falling usage, short time with the company and paying a lot per minute used. Churn peaks at 45% in month 11, which looks like contracts ending. |
| How well can we predict it? | XGBoost: test ROC-AUC 0.679, PR-AUC 0.461 (guessing gives 0.288). The riskiest 10% of customers hold 20% of all leavers, 1.95 times better than random. |
| Do groups need different actions? | Yes. Three behaviour groups, and the smallest, "dormant payers" (5% of customers, 5 minutes a month, $24 a month), leaves at 43.5%. |
| Who should we contact? | Rank by **risk × customer value**, not risk alone. That earns about 45% more on training data and 51% more on the test set. |
| What are the risks? | Customers aged 65+ are reached less often (67% vs 80 to 85% recall). The money figures assume a churn rate that is too high for real life, so they are for comparing options, not forecasting. |

## What makes this trustworthy

These are the checks I'd expect a reviewer to ask about, and each has its own section in the notebook.

- **Split before looking.** 20% of customers were locked away before any exploration or cleaning, and used exactly once.
- **Model chosen by a rule written in advance:** best PR-AUC; if others are within one standard deviation, the lowest Brier score, then the simplest.
- **All cleaning inside one scikit-learn pipeline,** refitted in every cross-validation fold, so nothing leaks from the validation data.
- **Leakage test.** Three retention-team columns might be recorded after a customer already wants to leave. Adding them back raised PR-AUC by only 0.002 (smaller than fold-to-fold noise), so they stay out.
- **Uncertainty shown:** 95% bootstrap intervals on test scores (PR-AUC 0.443 to 0.480) and Wilson intervals on every churn rate.
- **Calibration checked,** because the profit rule multiplies probabilities by money. Predicted and observed churn match closely.
- **Fairness checked** on recall and false-positive rate by age, income and marital status, using the four-fifths rule.
- **Dataset bias corrected.** The data was built with extra leavers (28.8% churn, against about 2 to 4% in reality). I applied a prior correction (King and Zeng, 2001) to show what changes: ranking stays the same; the money does not.

![Test set evaluation: ROC, precision-recall, calibration and cumulative gains](reports/figures/fig7_test_evaluation.png)

## Model comparison

Six models, each tried three ways for the class imbalance (none, class weights, SMOTE), all scored with 5-fold cross-validation on the same folds.

| Model | PR-AUC | ROC-AUC | Brier (lower is better) |
|---|---|---|---|
| Dummy (everyone gets the average risk) | 0.288 | 0.500 | 0.205 |
| Logistic regression | 0.407 ± 0.011 | 0.640 | 0.195 |
| Decision tree | 0.405 ± 0.011 | 0.638 | 0.196 |
| KNN | 0.395 ± 0.008 | 0.623 | 0.197 |
| Random forest | 0.446 ± 0.012 | 0.672 | 0.190 |
| **XGBoost (chosen)** | **0.464 ± 0.014** | **0.682** | **0.187** |

Rows shown use no imbalance treatment, which was the best or tied best for every model. The full table is in [reports/tables/model_comparison_cv.csv](reports/tables/model_comparison_cv.csv). Class weights and SMOTE did not improve ranking, and SMOTE made it worse. Lowering the cut-off worked better than resampling.

A ROC-AUC near 0.68 is typical for this dataset: churn here depends on many weak signals, and no single column correlates with it above 0.12. The test scores match cross-validation closely (0.461 vs 0.464), so the model is not overfitting.

## Why customers leave (SHAP)

![SHAP global importance and per-customer effects](reports/figures/fig12_shap_global.png)

SHAP values come straight from XGBoost's own TreeSHAP (`pred_contribs=True`), checked for additivity to within 3 × 10⁻⁶. The top drivers are handset age, time with the company, change in minutes and revenue per minute. Five of the top 15 are features I engineered, such as `RevenuePerMinute` and `ContractEndWindow`. SHAP shows what the model uses, not what causes churn.

## Customer groups and unusual customers

![K-Means segments and their churn rates](reports/figures/fig9_segments.png)

K-Means on 12 behaviour columns (churn not used) gives three groups that are stable across seeds and subsamples (adjusted Rand index 0.96 to 0.99), though they overlap:

| Segment | Share | Churn | Suggested action |
|---|---|---|---|
| Engaged heavy users | 41% | 26.2% | Protect service quality; loyalty rewards, not discounts |
| Light users, ageing handsets | 54% | 29.6% | Handset upgrade offer before months 10 to 13 |
| Dormant payers | 5% | 43.5% | Move them to a cheaper plan that fits their use |

An Isolation Forest flags the 2% most unusual customers. They leave at 43.9% against 28.5%, and most hardly use their phone. These go to a person for review, not to an automatic offer.

Each segment and risk band maps to an action, an owner and a success measure in the [action matrix](reports/figures/fig15_action_matrix.png).

## Fairness

![Recall and false-positive rate by group](reports/figures/fig16_fairness.png)

With the risk cut-off, income and marital status show no large gaps. Age does: leavers aged 65+ are caught 67% of the time against 80 to 85% for other ages (ratio 0.79, just under the four-fifths line; this group is small, n = 347). The value-based rule widens the gap, contacting 21% of the 65+ group against 49% of 18 to 34 year olds, because older customers spend less. I recommend a minimum contact rate per age band, a non-price action for low-spend groups, and a monthly check.

## Deployment design

![Proposed deployment with monitoring](reports/figures/fig18_deployment.png)

A monthly batch scoring design on Azure Machine Learning, with PSI drift alerts, calibration and fairness checks once labels arrive, a 10% random control group to measure real uplift, and a person who can override any score. It is a design, not a live system. Details in [docs/deployment_design.md](docs/deployment_design.md).

## Run it

**In the browser:** click the Colab badge above, then **Runtime > Run all**. The data downloads itself from Kaggle (no API key needed) and is checked against an MD5 checksum. Tuning random forest and XGBoost takes the longest.

**Locally:**

```bash
git clone https://github.com/AtueyiNnaemeka/telecom-churn-retention.git
cd telecom-churn-retention
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/churn_analysis.ipynb
```

The notebook writes its outputs under `/content/comp50071`, Colab's working folder. To run locally, change `BASE` in the first code cell to a local path.

## Use it as a package

The notebook's cleaning, model, segments and economics are also a small tested Python package, [`src/churn`](src/churn).

```bash
pip install -r requirements.txt -e ".[dev]"
python -m churn.train                      # downloads the data, trains, saves artifacts/churn_model.joblib
python -m churn.predict --input data/cell2cellholdout.csv --true-churn-rate 0.04
pytest                                     # unit tests on synthetic data
```

`churn.predict` writes a contact list ranked by the expected value of contacting each customer, with their risk band, segment, top three reasons and suggested action.

```python
import joblib
from churn.score import score

bundle = joblib.load("artifacts/churn_model.joblib")
score(bundle, customers_df, true_churn_rate=0.04).head()
```

**How it's checked.** On every push, GitHub Actions lints the code, runs the unit tests, then retrains on the real data and **fails if the notebook's test PR-AUC (0.461) is not reproduced** to within 0.015. Streamlit Community Cloud redeploys the demo automatically on every push.

## Repository layout

```
├── notebooks/churn_analysis.ipynb   the full analysis, with outputs
├── src/churn/                       the same pipeline as a package
│   ├── features.py                  cleaning and feature engineering
│   ├── model.py                     training, segments, anomaly detector
│   ├── score.py                     risk, SHAP reasons, band, action
│   ├── economics.py                 profit cut-offs, prior correction, PSI
│   ├── train.py / predict.py        command-line tools
├── tests/                           unit tests on synthetic data
├── app/                             the interactive demo (Streamlit)
├── reports/figures/                 all 18 figures
├── reports/tables/                  key results as CSV
├── docs/model_card.md               intended use, limits, fairness
├── docs/deployment_design.md        how this would run in production
├── data/README.md                   where the data comes from
└── .github/workflows/ci.yml         lint, tests and reproducibility check
```

## Limits and what I'd do next

- **The data is old and was built with extra leavers.** Probabilities need correcting to a company's real churn rate before use.
- **No contract end dates.** The month 11 peak strongly suggests contracts ending, but I can't confirm it.
- **Profit figures rest on assumed numbers** ($30 offer, 30% success, 12 months, 60% margin). A small randomised trial should replace them.
- **Feature selection for logistic regression and KNN used the whole training set,** so their cross-validation scores may be slightly optimistic. This doesn't affect XGBoost, which used all features.
- **Next:** uplift modelling (who responds to an offer, not just who leaves), survival analysis for timing, and probability calibration per segment.

## Tech stack

Python, pandas, scikit-learn, XGBoost, imbalanced-learn, statsmodels, matplotlib, seaborn, Streamlit, Altair, pytest, GitHub Actions, Streamlit Community Cloud. Methods: gradient boosting, random forest, logistic regression, KNN, K-Means, PCA, Isolation Forest, TreeSHAP, bootstrap intervals, Population Stability Index.

## About

Built by Nnaemeka Atueyi. This started as coursework for a university machine learning module (COMP50071) and was extended for this portfolio. The data is the public [Cell2Cell churn dataset on Kaggle](https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom); it has no stated licence, so it is linked, not included. "ABC Telecommunications" is a fictional company used to frame the business questions.
