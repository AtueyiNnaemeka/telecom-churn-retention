# Deployment design (proposed, not deployed)

![Proposed deployment](../reports/figures/fig18_deployment.png)

A retention team needs a contact list once a month, not instant predictions. So this is a **batch** design.

## Flow

1. **Data sources.** Monthly snapshot of billing, usage, CRM, handset and network data.
2. **Feature pipeline.** The same `ChurnFeatures` code used in training, plus data-quality checks (missing blocks, impossible values).
3. **Monthly batch scoring.** The registered, versioned XGBoost pipeline produces a prior-corrected risk, a segment and an anomaly flag for every customer.
4. **Retention decision.** Contact if `probability × customer value > offer cost`. The action matrix picks the action by segment and risk band. Anomalies go to manual review. Each customer comes with their top SHAP reasons.
5. **Retention team and control group.** A random 10% is held back as a control to measure the real effect of offers. A person can override any score.
6. **Monitoring (monthly).**
   - Input drift: PSI per feature. Alert at 0.10, retrain at 0.25.
   - Score drift: PSI of predicted risk.
   - Calibration and PR-AUC once churn labels arrive, about two months later.
   - Fairness: recall and contact rate by age band.
   - Campaign: churn and revenue kept versus the control group.
7. **Retrain and review.** Triggered by drift, falling PR-AUC or a fairness alert. A new model must beat the current one on fresh data before it replaces it.

## Platform choice

All three major clouds can run monthly batch scoring. Status checked December 2026:

| | AWS SageMaker AI | Azure Machine Learning | Google Vertex AI |
|---|---|---|---|
| Batch scoring | Batch Transform | Batch endpoints (scale to zero) | Batch inference |
| Drift monitoring | Model Monitor | Data, prediction and attribution drift; PSI built in | Model Monitoring (v2 in preview) |
| Explainability and fairness | Clarify | Responsible AI dashboard (Fairlearn) | Explainable AI |
| Caveat | Model Monitor and Clarify closed to new customers | Attribution drift and performance signals in preview | Explainable AI unavailable from 16 Mar 2027 |

**Recommendation: Azure Machine Learning.** It has PSI-based drift monitoring and a fairness dashboard built in, both of which this design relies on, and charges only for the compute and storage used.

## Mapping to Azure ML

| Design step | Azure ML feature |
|---|---|
| 3. Versioned model | Model registry |
| 3. Monthly scoring | Batch endpoint on a schedule |
| 6. Drift monitoring | Model monitoring (PSI, Jensen-Shannon), alerts via Event Grid |
| 6. Fairness | Responsible AI dashboard |
