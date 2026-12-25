"""Train the churn model, the segments and the anomaly detector, and bundle them for scoring."""

import platform

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import ANOMALY_SHARE, ASSUMPTIONS, DEFAULT_THRESHOLDS, N_SEGMENTS, SEED, XGB_PARAMS
from .data import features_and_target, split
from .economics import best_cutoff
from .features import make_segment_space, preprocessing_steps, segment_raw_units


def make_churn_model(params=None):
    """Preprocessing plus XGBoost, as one pipeline (no resampling: it did not help in the notebook)."""
    p = {**XGB_PARAMS, **(params or {})}
    model = XGBClassifier(random_state=SEED, n_jobs=-1, tree_method="hist", eval_metric="logloss", **p)
    return Pipeline(preprocessing_steps() + [("model", model)]).set_output(transform="pandas")


def monthly_revenue(X, fill_value):
    return X["MonthlyRevenue"].fillna(fill_value).clip(lower=0).to_numpy(dtype=float)


def lift_table(y, p, shares=(0.10, 0.20, 0.30)):
    y, order = np.asarray(y), np.argsort(-np.asarray(p))
    rows = []
    for share in shares:
        hit = y[order[: int(round(share * len(y)))]]
        rows.append({"top_share": share, "churn_rate": float(hit.mean()), "lift": float(hit.mean() / y.mean()),
                     "share_of_churners": float(hit.sum() / y.sum())})
    return rows


def name_segments(raw, labels):
    """Name clusters by usage, so names stay right if K-Means numbers them differently."""
    minutes = raw["MonthlyMinutes"].groupby(labels).median()
    names = {int(minutes.idxmin()): "Dormant payers", int(minutes.idxmax()): "Engaged heavy users"}
    names.update({int(k): "Light users, ageing handsets" for k in minutes.index if int(k) not in names})
    return names


def out_of_fold(X, y, params=None, n_splits=5):
    oof = np.zeros(len(y))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr, va in cv.split(X, y):
        oof[va] = make_churn_model(params).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
    return oof


def typical_customer(X):
    """A synthetic 'typical' customer: median for numeric columns, most common value for the rest."""
    row = {c: (X[c].median() if pd.api.types.is_numeric_dtype(X[c]) else X[c].mode().iloc[0]) for c in X.columns}
    return pd.DataFrame([row])[X.columns].astype(X.dtypes.to_dict())


def train_bundle(df, params=None, cv_thresholds=True, n_splits=5):
    """Fit everything on the training split, score the test split once, and return a bundle for scoring.

    cv_thresholds=True finds the contact cut-offs from out-of-fold predictions, as the notebook does.
    False skips that (much faster) and uses the notebook's cut-offs instead.
    """
    X, y = features_and_target(df)
    X_train, X_test, y_train, y_test = split(X, y)
    revenue_fill = float(X_train["MonthlyRevenue"].median())

    model = make_churn_model(params).fit(X_train, y_train)
    p_test = model.predict_proba(X_test)[:, 1]

    if cv_thresholds:
        oof = out_of_fold(X_train, y_train, params, n_splits)
        rev = monthly_revenue(X_train, revenue_fill)
        profit = best_cutoff(oof, y_train.values, rev, **ASSUMPTIONS)["cutoff"]
        robust = best_cutoff(oof, y_train.values, rev, **{**ASSUMPTIONS, "offer_cost": 60.0})["cutoff"]
        thresholds = {"profit": profit, "robust": robust, "source": f"{n_splits}-fold out-of-fold"}
    else:
        thresholds = {**DEFAULT_THRESHOLDS, "source": "notebook defaults"}

    segment_space = make_segment_space().fit(X_train)
    S = segment_space.transform(X_train)
    kmeans = KMeans(n_clusters=N_SEGMENTS, n_init=10, random_state=SEED).fit(S)
    segment_names = name_segments(segment_raw_units(segment_space, X_train), kmeans.labels_)
    iso = IsolationForest(n_estimators=300, contamination=ANOMALY_SHARE, random_state=SEED, n_jobs=-1).fit(S)

    metrics = {"test_pr_auc": float(average_precision_score(y_test, p_test)),
               "test_roc_auc": float(roc_auc_score(y_test, p_test)),
               "test_brier": float(brier_score_loss(y_test, p_test)),
               "test_base_rate": float(y_test.mean()),
               "test_lift": lift_table(y_test, p_test),
               "n_train": int(len(y_train)), "n_test": int(len(y_test)),
               "thresholds": thresholds}

    return {"model": model, "segment_space": segment_space, "kmeans": kmeans, "iso": iso,
            "segment_names": segment_names, "thresholds": thresholds, "assumptions": dict(ASSUMPTIONS),
            "sample_rate": float(y_train.mean()), "revenue_fill": revenue_fill,
            "reference_scores": np.sort(p_test), "typical_customer": typical_customer(X_train),
            "input_columns": list(X.columns), "metrics": metrics,
            "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                         "xgboost": xgboost.__version__}}
