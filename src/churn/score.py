"""Score customers: risk, reasons, segment, anomaly flag, risk band and suggested action."""

import numpy as np
import pandas as pd
import xgboost as xgb

from .config import ACTION_MATRIX, ANOMALY_ACTION
from .economics import prior_correct, value_if_saved
from .model import monthly_revenue


def model_inputs(model, X):
    """The exact feature matrix the XGBoost step sees."""
    return model[:-1].transform(X)


def shap_contributions(model, X):
    """Exact TreeSHAP values from XGBoost itself, in log-odds. Returns (contributions, bias)."""
    Xm = model_inputs(model, X)
    booster = model.named_steps["model"].get_booster()
    contrib = booster.predict(xgb.DMatrix(Xm.values, feature_names=list(Xm.columns)), pred_contribs=True)
    return pd.DataFrame(contrib[:, :-1], columns=Xm.columns, index=X.index), float(contrib[0, -1])


def risk_band(p, thresholds):
    return np.select([p >= thresholds["robust"], p >= thresholds["profit"]], ["High", "Medium"], "Low")


def score(bundle, X, true_churn_rate=None, n_reasons=3):
    """Score raw customer rows (the 56 input columns). Extra columns such as CustomerID or Churn are ignored.

    true_churn_rate: if given, also returns probabilities corrected from the sample's churn rate to this one.
    """
    X = X[bundle["input_columns"]]
    p = bundle["model"].predict_proba(X)[:, 1]
    S = bundle["segment_space"].transform(X)
    segment = pd.Series(bundle["kmeans"].predict(S)).map(bundle["segment_names"]).to_numpy()
    anomaly = bundle["iso"].predict(S) == -1
    band = risk_band(p, bundle["thresholds"])

    a = bundle["assumptions"]
    p_for_money = p if true_churn_rate is None else prior_correct(p, true_churn_rate, bundle["sample_rate"])
    value = value_if_saved(monthly_revenue(X, bundle["revenue_fill"]), **a)

    contrib, _ = shap_contributions(bundle["model"], X)
    reasons = [", ".join(row[row > 0].sort_values(ascending=False).index[:n_reasons]) for _, row in contrib.iterrows()]

    out = pd.DataFrame({
        "churn_probability": p,
        "risk_percentile": np.searchsorted(bundle["reference_scores"], p) / len(bundle["reference_scores"]),
        "risk_band": band,
        "segment": segment,
        "anomaly": anomaly,
        "expected_value_of_contact": p_for_money * value - a["offer_cost"],
        "top_reasons": reasons,
    }, index=X.index)
    if true_churn_rate is not None:
        out.insert(1, "corrected_probability", p_for_money)
    out["action"] = [ANOMALY_ACTION if an else ACTION_MATRIX[(s, b)]
                     for s, b, an in zip(segment, band, anomaly, strict=True)]
    return out
