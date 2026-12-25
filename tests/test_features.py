import numpy as np

from churn.config import ENGINEERED, LEAKAGE_COLS
from churn.data import features_and_target
from churn.features import ChurnFeatures, make_preprocessor


def test_leakage_columns_dropped_and_engineered_added(cell2cell):
    X, _ = features_and_target(cell2cell)
    out = ChurnFeatures().fit(X).transform(X)
    assert not set(LEAKAGE_COLS) & set(out.columns)
    assert set(ENGINEERED) <= set(out.columns)


def test_leakage_columns_kept_when_asked(cell2cell):
    X, _ = features_and_target(cell2cell)
    out = ChurnFeatures(drop_leakage=False).fit(X).transform(X)
    assert set(LEAKAGE_COLS) <= set(out.columns)


def test_negative_revenue_becomes_missing_then_flagged(cell2cell):
    X, _ = features_and_target(cell2cell)
    f = ChurnFeatures().fit(X)
    neg = X[X["MonthlyRevenue"] < 0]
    assert len(neg) > 0
    assert f._clean(neg)["MonthlyRevenue"].isna().all()


def test_pipeline_output_is_complete_and_numeric(cell2cell):
    X, _ = features_and_target(cell2cell)
    Z = make_preprocessor().fit(X).transform(X)
    assert Z.isna().sum().sum() == 0
    assert all(np.issubdtype(t, np.number) for t in Z.dtypes)


def test_unseen_categories_do_not_break_scoring(cell2cell):
    X, _ = features_and_target(cell2cell)
    pre = make_preprocessor().fit(X)
    new = X.head(3).copy()
    new["ServiceArea"] = "ZZZNEW999"
    new["Occupation"] = "Astronaut"
    Z = pre.transform(new)
    assert list(Z.columns) == list(pre.transform(X.head(1)).columns)
    assert Z.isna().sum().sum() == 0


def test_same_columns_for_one_row_and_many(cell2cell):
    X, _ = features_and_target(cell2cell)
    pre = make_preprocessor().fit(X)
    assert list(pre.transform(X.head(1)).columns) == list(pre.transform(X).columns)
