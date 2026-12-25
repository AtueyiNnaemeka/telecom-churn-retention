import joblib
import numpy as np

from churn.config import ACTION_MATRIX, ANOMALY_ACTION, SEGMENT_ORDER
from churn.data import features_and_target
from churn.score import score, shap_contributions


def test_bundle_has_sensible_metrics(bundle):
    m = bundle["metrics"]
    assert 0.5 < m["test_roc_auc"] <= 1
    assert m["test_pr_auc"] > m["test_base_rate"]
    assert 0 <= bundle["thresholds"]["profit"] <= 1


def test_three_named_segments(bundle):
    assert sorted(bundle["segment_names"].values()) == sorted(SEGMENT_ORDER)


def test_scoring_output(bundle, cell2cell):
    out = score(bundle, cell2cell.head(50))
    assert len(out) == 50
    assert out["churn_probability"].between(0, 1).all()
    assert out["risk_percentile"].between(0, 1).all()
    assert set(out["risk_band"]) <= {"High", "Medium", "Low"}
    assert set(out["action"]) <= set(ACTION_MATRIX.values()) | {ANOMALY_ACTION}


def test_prior_correction_in_scoring(bundle, cell2cell):
    out = score(bundle, cell2cell.head(20), true_churn_rate=0.04)
    assert (out["corrected_probability"] < out["churn_probability"]).all()


def test_shap_adds_up_to_the_model_output(bundle, cell2cell):
    X, _ = features_and_target(cell2cell.head(20))
    contrib, bias = shap_contributions(bundle["model"], X)
    p = bundle["model"].predict_proba(X)[:, 1]
    logit = np.log(p / (1 - p))
    assert np.allclose(contrib.sum(axis=1) + bias, logit, atol=1e-4)


def test_bundle_survives_save_and_load(bundle, cell2cell, tmp_path):
    path = tmp_path / "bundle.joblib"
    joblib.dump(bundle, path)
    again = joblib.load(path)
    a = score(bundle, cell2cell.head(5))["churn_probability"]
    b = score(again, cell2cell.head(5))["churn_probability"]
    assert np.allclose(a, b)


def test_typical_customer_can_be_scored(bundle):
    out = score(bundle, bundle["typical_customer"])
    assert len(out) == 1
