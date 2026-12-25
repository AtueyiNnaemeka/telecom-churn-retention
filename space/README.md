---
title: Churn Risk Explorer
emoji: 📉
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Telecom churn risk, SHAP reasons and retention economics
---

# Churn risk explorer

Score a telecom customer, see why the model rates them as it does, and decide whether a retention offer pays.

XGBoost trained on 51,047 customers from the public Cell2Cell dataset. The model trains once when the Space builds.

Full analysis, model card and fairness check: https://github.com/AtueyiNnaemeka/telecom-churn-retention

This Space is deployed automatically from that repository by GitHub Actions.
