"""Cleaning and feature engineering for the raw Cell2Cell columns (notebook section 2.4)."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import LEAKAGE_COLS, LOG_FEATURES, ONE_HOT_COLS, SEG_FEATURES


class ChurnFeatures(BaseEstimator, TransformerMixin):
    """Clean the raw columns and add engineered features.

    Everything learnt from data (Yes/No columns, frequencies, category levels, outlier caps)
    is learnt in fit(), so the same rules apply unchanged to validation, test and new customers.
    """

    def __init__(self, drop_leakage=True, cap_quantiles=(0.01, 0.99)):
        self.drop_leakage = drop_leakage
        self.cap_quantiles = cap_quantiles

    def _clean(self, X):
        X = X.copy()
        # Missing-value flags first, so they record the raw state of the data
        X["Billing_missing"] = X["MonthlyRevenue"].isna().astype(int)
        X["UsageChange_missing"] = X["PercChangeMinutes"].isna().astype(int)
        X["Age_missing"] = (X["AgeHH1"].isna() | (X["AgeHH1"] == 0)).astype(int)
        X["AgeHH2_zero"] = (X["AgeHH2"] == 0).astype(int)
        X["Income_unknown"] = (X["IncomeGroup"] == 0).astype(int)
        X["HandsetPrice_unknown"] = (X["HandsetPrice"] == "Unknown").astype(int)
        X["Homeownership_known"] = (X["Homeownership"] == "Known").astype(int)
        # Impossible or placeholder values become missing (imputed later)
        for c in ["MonthlyRevenue", "TotalRecurringCharge", "CurrentEquipmentDays"]:
            X[c] = X[c].astype(float)
            X.loc[X[c] < 0, c] = np.nan
        X["AgeHH1"] = X["AgeHH1"].astype(float)
        X.loc[X["AgeHH1"] == 0, "AgeHH1"] = np.nan
        X["IncomeGroup"] = X["IncomeGroup"].astype(float)
        X.loc[X["IncomeGroup"] == 0, "IncomeGroup"] = np.nan
        X["HandsetPrice"] = pd.to_numeric(X["HandsetPrice"], errors="coerce")
        # Simple encodings
        for c in self.yes_no_cols_:
            X[c] = (X[c] == "Yes").astype(int)
        X["CreditRating"] = X["CreditRating"].astype(str).str[0].astype(int)   # '1-Highest' -> 1 ... '7-Lowest' -> 7
        X["Market"] = X["ServiceArea"].str[:3]                                  # e.g. 'NYC', 'LAX'
        # Engineered features
        calls = X["PeakCallsInOut"] + X["OffPeakCallsInOut"]
        X["DroppedCallRate"] = X["DroppedBlockedCalls"] / (calls + 1)
        X["RevenuePerMinute"] = X["MonthlyRevenue"] / (X["MonthlyMinutes"] + 1)
        X["OverageShare"] = X["OverageMinutes"] / (X["MonthlyMinutes"] + 1)
        X["CareCallsPerTenureMonth"] = X["CustomerCareCalls"] / X["MonthsInService"]
        X["EquipmentAgeBand"] = pd.cut(X["CurrentEquipmentDays"], [-1, 180, 365, 545, 730, 1095, np.inf],
                                       labels=False).astype(float)
        X["HandsetNeverUpgraded"] = (X["CurrentEquipmentDays"] / 30.44 >= X["MonthsInService"] - 1).astype(int)
        X["ContractEndWindow"] = X["MonthsInService"].between(10, 13).astype(int)
        return X.drop(columns="Homeownership")

    def _encode(self, X):
        X["ServiceArea_freq"] = X["ServiceArea"].map(self.area_freq_).astype(float).fillna(0)
        X["Market_freq"] = X["Market"].map(self.market_freq_).astype(float).fillna(0)
        X = X.drop(columns=["ServiceArea", "Market"])
        for c, levels in self.levels_.items():
            for lv in levels[1:]:                                   # first level is the reference
                X[f"{c}_{lv}"] = (X[c] == lv).astype(int)
            X = X.drop(columns=c)
        if self.drop_leakage:
            X = X.drop(columns=LEAKAGE_COLS)
        return X

    def fit(self, X, y=None):
        objects = X.select_dtypes(exclude="number").columns
        self.yes_no_cols_ = [c for c in objects if c not in ONE_HOT_COLS
                             and set(X[c].dropna().unique()) <= {"Yes", "No"}]
        C = self._clean(X)
        self.area_freq_ = C["ServiceArea"].value_counts(normalize=True)
        self.market_freq_ = C["Market"].value_counts(normalize=True)
        self.levels_ = {c: sorted(C[c].dropna().unique()) for c in ONE_HOT_COLS}
        E = self._encode(C)
        lo, hi = self.cap_quantiles
        continuous = [c for c in E.columns if E[c].nunique() > 10]
        self.caps_ = {c: (E[c].quantile(lo), E[c].quantile(hi)) for c in continuous}
        self.feature_names_ = E.columns.tolist()
        return self

    def transform(self, X):
        E = self._encode(self._clean(X))
        for c, (lo, hi) in self.caps_.items():
            E[c] = E[c].clip(lo, hi)
        return E[self.feature_names_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)


class ColumnSelect(BaseEstimator, TransformerMixin):
    """Keep only the given columns."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[self.columns]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns)


def preprocessing_steps(drop_leakage=True, scale=True):
    """Clean -> engineer -> impute (median) -> scale, as a list of pipeline steps."""
    steps = [("features", ChurnFeatures(drop_leakage=drop_leakage)),
             ("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def make_preprocessor(drop_leakage=True, scale=True):
    return Pipeline(preprocessing_steps(drop_leakage, scale)).set_output(transform="pandas")


def log_skewed(X):
    X = X.copy()
    X[LOG_FEATURES] = np.log1p(X[LOG_FEATURES].clip(lower=0))
    return X


def make_segment_space():
    """The 12 behaviour columns, cleaned, log-transformed and scaled (notebook 4.1)."""
    return Pipeline([
        ("features", ChurnFeatures()),
        ("impute", SimpleImputer(strategy="median")),
        ("select", ColumnSelect(SEG_FEATURES)),
        ("log", FunctionTransformer(log_skewed, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ]).set_output(transform="pandas")


def segment_raw_units(segment_space, X):
    """The 12 behaviour columns in original units (cleaned and imputed, not logged or scaled)."""
    s = segment_space.named_steps
    return s["select"].transform(s["impute"].transform(s["features"].transform(X)))
