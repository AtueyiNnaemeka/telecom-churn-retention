"""Retention economics, prior correction and drift (notebook sections 5.3, 5.6 and 6.1)."""

import numpy as np
import pandas as pd


def value_if_saved(monthly_revenue, success_rate, months_retained, margin, **_):
    """Expected value of contacting a customer who would otherwise leave."""
    return success_rate * margin * months_retained * np.asarray(monthly_revenue, dtype=float)


def profit_curve(p, y, revenue, offer_cost, success_rate, months_retained, margin):
    """Profit from contacting the top-k customers by risk, for every k from 0 to n."""
    order = np.argsort(-np.asarray(p))
    gain = np.asarray(y)[order] * success_rate * margin * months_retained * np.asarray(revenue)[order]
    return np.r_[0, np.cumsum(gain - offer_cost)], np.r_[1.0, np.asarray(p)[order]]


def best_cutoff(p, y, revenue, **assumptions):
    """Cut-off that maximises expected profit, with the share contacted and profit per 1,000 customers."""
    profit, thresholds = profit_curve(p, y, revenue, **assumptions)
    k = int(np.argmax(profit))
    return {"cutoff": float(thresholds[k]) if k > 0 else 1.0,
            "share_contacted": k / len(p),
            "profit_per_1000": float(profit[k] / len(p) * 1000)}


def prior_correct(p, true_rate, sample_rate):
    """Rescale probabilities from the sample's churn rate to the real one (King and Zeng, 2001)."""
    p = np.asarray(p, dtype=float)
    a = p * true_rate / sample_rate
    b = (1 - p) * (1 - true_rate) / (1 - sample_rate)
    return a / (a + b)


def psi(expected, actual, bins=10):
    """Population Stability Index. Below 0.10 stable, 0.10 to 0.25 moderate shift, above 0.25 major shift."""
    e, a = pd.Series(expected), pd.Series(actual)
    if e.dtype == object or e.nunique() <= 12:
        cats = e.astype(str).value_counts().index
        ep = e.astype(str).value_counts(normalize=True).reindex(cats).values
        ap = a.astype(str).value_counts(normalize=True).reindex(cats).fillna(0).values
    else:
        e, a = e.dropna(), a.dropna()
        edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
        edges = np.r_[-np.inf, edges[1:-1], np.inf]
        ep = np.histogram(e, edges)[0] / len(e)
        ap = np.histogram(a, edges)[0] / len(a)
    ep, ap = np.clip(ep, 1e-4, None), np.clip(ap, 1e-4, None)
    return float(((ap - ep) * np.log(ap / ep)).sum())
