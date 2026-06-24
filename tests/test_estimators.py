"""The core honesty tests: the causal estimators must recover a known truth, and
the naive estimator must visibly fail. These are what make the project's claims
defensible rather than asserted.
"""

import numpy as np

from pricing.data import make_dml_data, make_iv_data
from pricing.estimators import (
    dml_elasticity,
    iv_elasticity,
    ols_elasticity,
)


def test_iv_recovers_truth_naive_fails():
    df = make_iv_data(n=6000, beta=-1.8, seed=1)
    truth = df.attrs["true_beta"]

    naive = ols_elasticity(df).estimate
    iv = iv_elasticity(df, instruments=["cost_shock"])

    # The naive estimate is badly biased by the unobserved demand shock: it is off
    # by more than 1.0 in elasticity units (in fact it points the wrong way).
    assert abs(naive - truth) > 1.0

    # 2SLS recovers the truth.
    assert abs(iv.estimate - truth) < 0.1

    # And the instrument is strong.
    assert iv.extra["first_stage_F"] > 50


def test_iv_confidence_interval_covers_truth():
    df = make_iv_data(n=6000, beta=-1.8, seed=2)
    truth = df.attrs["true_beta"]
    iv = iv_elasticity(df, instruments=["cost_shock"])
    assert iv.ci_low < truth < iv.ci_high


def test_dml_recovers_truth_controls_not_enough():
    df = make_dml_data(n=6000, beta=-1.8, seed=3)
    truth = df.attrs["true_beta"]
    controls = df.attrs["controls"]

    naive = ols_elasticity(df).estimate
    linear_controls = ols_elasticity(df, controls=controls).estimate
    dml = dml_elasticity(df, controls=controls, seed=3).estimate

    # Naive is biased.
    assert abs(naive - truth) > 0.3
    # Linear controls help but the confounding is non-linear, so bias remains.
    assert abs(linear_controls - truth) > 0.1
    # DML with flexible nuisances recovers the truth.
    assert abs(dml - truth) < 0.15
    # And DML is meaningfully closer than linear controls.
    assert abs(dml - truth) < abs(linear_controls - truth)


def test_first_stage_f_low_for_weak_instrument():
    # A pure-noise instrument should produce a small first-stage F.
    df = make_iv_data(n=4000, seed=4)
    rng = np.random.default_rng(0)
    df = df.copy()
    df["noise_iv"] = rng.standard_normal(len(df))
    iv = iv_elasticity(df, instruments=["noise_iv"])
    assert iv.extra["first_stage_F"] < 10
