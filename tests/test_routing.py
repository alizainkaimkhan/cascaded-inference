import numpy as np
import pytest

from cascade.metrics import auroc
from cascade.routing import LogisticCombiner, apply_threshold, kept_accuracy_curve, tune_threshold


def test_tune_threshold_picks_most_permissive_cutoff():
    conf = np.array([0.99, 0.95, 0.90, 0.80, 0.70, 0.60])
    corr = np.array([1, 1, 1, 0, 1, 0])
    # kept accuracy by cut-off: 1, 1, 1, .75, .8, .667
    assert tune_threshold(conf, corr, 0.80) == 0.70
    assert tune_threshold(conf, corr, 0.90) == 0.90
    assert tune_threshold(conf, corr, 0.60) == 0.60


def test_ties_are_kept_together():
    conf = np.array([0.9, 0.9, 0.9, 0.5])
    corr = np.array([1, 1, 0, 1])
    values, kept, acc = kept_accuracy_curve(conf, corr)
    assert list(values) == [0.9, 0.5]
    assert np.allclose(kept, [0.75, 1.0]) and np.allclose(acc, [2 / 3, 0.75])
    # 2/3 < 0.7 at the 0.9 group, but keeping everything gives 0.75
    assert tune_threshold(conf, corr, 0.7) == 0.5


def test_unreachable_target_escalates_everything():
    c = tune_threshold(np.array([0.9, 0.8]), np.array([0, 1]), 0.99)
    assert c == float("inf")
    r = apply_threshold([0.9, 0.8], [0, 1], [1, 1], c)
    assert r["call_rate"] == 1.0 and np.isnan(r["kept_accuracy"]) and r["system_accuracy"] == 1.0


def test_apply_threshold_counts():
    r = apply_threshold([0.95, 0.5, 0.92, 0.3], [1, 0, 0, 1], [1, 1, 1, 0], 0.9)
    assert r["call_rate"] == 0.5
    assert r["kept_accuracy"] == 0.5
    assert r["system_accuracy"] == 0.5  # kept: 1, 0; escalated: 1, 0


def test_combiner_recovers_logistic_model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 2))
    w = np.array([0.3, 1.5, -0.8])
    y = rng.random(20000) < 1 / (1 + np.exp(-(w[0] + X @ w[1:])))
    m = LogisticCombiner(l2=0).fit(X, y)
    # standardised coefficients; X is already ~standard normal
    assert np.allclose(m.coef_, w, atol=0.06)
    p = m.predict_proba(X)
    assert abs(p.mean() - y.mean()) < 1e-6  # intercept matches the base rate exactly at the optimum


def test_combiner_beats_each_signal_when_both_carry_information():
    rng = np.random.default_rng(1)
    n = 6000
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = rng.random(n) < 1 / (1 + np.exp(-(a + b)))
    X = np.column_stack([a, b])
    m = LogisticCombiner().fit(X[:3000], y[:3000])
    s = m.predict_proba(X[3000:])
    yt = y[3000:]
    assert auroc(s, yt) > max(auroc(a[3000:], yt), auroc(b[3000:], yt)) + 0.03


def test_combiner_handles_constant_feature():
    X = np.column_stack([np.linspace(-1, 1, 200), np.ones(200)])
    y = X[:, 0] > 0
    p = LogisticCombiner().fit(X, y).predict_proba(X)
    assert np.all(np.isfinite(p))


def test_cost_curve_and_matched_point():
    import importlib.util
    from pathlib import Path

    import pandas as pd
    spec = importlib.util.spec_from_file_location(
        "cse", Path(__file__).resolve().parents[1] / "scripts" / "cost_subjects_errors.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    s = pd.DataFrame({"msp_logodds": [3.0, -1.0, 2.0, 0.0], "correct": [1.0, 0.0, 1.0, 0.0],
                      "frontier_correct": [1.0, 1.0, 0.0, 1.0], "frontier_cost": [1.0, 2.0, 3.0, 4.0]})
    cv = m.curve(s)
    # escalation order: -1.0 (item 1), 0.0 (item 3), 2.0, 3.0
    assert list(cv["accuracy"]) == [0.5, 0.75, 1.0, 0.75, 0.75]
    assert list(cv["cost_per_item"]) == [0.0, 0.5, 1.5, 2.25, 2.5]
    assert m.cheapest_for(cv, 0.8)["call_rate"] == 0.5
    assert m.cheapest_for(cv, 1.01) is None
