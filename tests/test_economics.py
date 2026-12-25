import numpy as np
import pytest

from churn.economics import best_cutoff, prior_correct, profit_curve, psi


def test_prior_correction_is_identity_at_the_sample_rate():
    p = np.array([0.1, 0.5, 0.9])
    assert np.allclose(prior_correct(p, 0.288, 0.288), p)


def test_prior_correction_lowers_probabilities_and_keeps_order():
    p = np.array([0.1, 0.3, 0.6, 0.9])
    c = prior_correct(p, 0.04, 0.288)
    assert (c < p).all()
    assert (np.argsort(c) == np.argsort(p)).all()


def test_psi_is_near_zero_for_identical_data():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0, abs=1e-9)


def test_psi_flags_a_large_shift():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(0, 1, 5000), rng.normal(2, 1, 5000)) > 0.25


def test_profit_curve_starts_at_zero_and_best_cutoff_is_valid():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    rev = np.full(1000, 50.0)
    a = {"offer_cost": 30.0, "success_rate": 0.3, "months_retained": 12, "margin": 0.6}
    profit, _ = profit_curve(p, y, rev, **a)
    assert profit[0] == 0
    best = best_cutoff(p, y, rev, **a)
    assert 0 <= best["cutoff"] <= 1
    assert best["profit_per_1000"] == pytest.approx(profit.max() / 1000 * 1000)
