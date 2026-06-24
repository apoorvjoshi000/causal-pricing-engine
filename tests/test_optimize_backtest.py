"""The optimizer's numeric solution must match the closed-form markup, profit must
be maximal at the recommendation, and the backtest must produce a coherent lift.
"""

import numpy as np

from pricing.backtest import counterfactual_backtest
from pricing.data import add_holdout_period, make_iv_data
from pricing.optimize import (
    optimal_price_closed_form,
    optimize_price,
    profit_curve,
)


def test_numeric_matches_closed_form():
    cost, elasticity = 10.0, -1.8
    closed = optimal_price_closed_form(cost, elasticity)
    # Wide guardrails so they do not bind; current price chosen near closed form.
    rec = optimize_price(
        current_price=closed,
        current_qty=100.0,
        unit_cost=cost,
        elasticity=elasticity,
        floor=0.3,
        ceiling=3.0,
    )
    assert abs(rec.recommended_price - closed) / closed < 0.01


def test_profit_is_maximal_at_recommendation():
    rec = optimize_price(20.0, 100.0, 10.0, -2.0, floor=0.5, ceiling=2.0)
    curve = profit_curve(20.0, 100.0, 10.0, -2.0, n=200, span=(0.5, 2.0))
    assert rec.recommended_profit >= curve[:, 3].max() - 1e-6


def test_inelastic_demand_rejected_by_closed_form():
    # Elasticity > -1 means raising price always helps; closed form must refuse.
    import pytest

    with pytest.raises(ValueError):
        optimal_price_closed_form(10.0, -0.5)


def test_backtest_runs_and_is_coherent():
    df = add_holdout_period(make_iv_data(n=3000, seed=7), seed=7)
    elasticity = df.attrs["true_beta"]
    holdout = df[df["period"] == "holdout"]
    bt = counterfactual_backtest(holdout, elasticity)

    assert bt.n_rows == len(holdout)
    assert np.isfinite(bt.profit_lift_pct)
    # Optimizing against the true elasticity cannot lower modelled profit.
    assert bt.counterfactual_profit >= bt.actual_profit - 1e-6
