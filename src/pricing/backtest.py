"""Validate the recommendation without shipping a price change.

Two honest checks:

  out_of_sample_elasticity   re-estimate the elasticity on a held-out period and
                             confirm it agrees with the in-sample estimate. If the
                             number is stable out of sample, it is more likely to be
                             a real structural quantity than an artifact of one
                             window. (On synthetic data we also compare to the known
                             truth.)

  counterfactual_backtest    over the holdout rows, replace the actual price with the
                             recommended price, predict the quantity that the
                             estimated constant-elasticity demand curve implies, and
                             compare profit. Reported as a percentage lift.

The counterfactual is model-based: it assumes the estimated elasticity holds on the
holdout and that competitors do not react. It is evidence, not a guarantee, which is
why the real rollout still needs a price A/B test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .estimators import dml_elasticity, iv_elasticity, ols_elasticity
from .optimize import optimize_price


@dataclass
class BacktestResult:
    actual_profit: float
    counterfactual_profit: float
    n_rows: int
    mean_price_change_pct: float

    @property
    def profit_lift_pct(self) -> float:
        if self.actual_profit == 0:
            return float("nan")
        return 100.0 * (self.counterfactual_profit / self.actual_profit - 1.0)


def out_of_sample_elasticity(
    df: pd.DataFrame,
    period_col: str = "period",
    method: str = "dml",
    controls: list[str] | None = None,
    instruments: list[str] | None = None,
    **kwargs,
):
    """Estimate the elasticity separately on the train and holdout periods."""
    def _estimate(sub: pd.DataFrame):
        if method == "dml":
            return dml_elasticity(sub, controls=controls, **kwargs)
        if method == "iv":
            return iv_elasticity(sub, instruments=instruments, controls=controls, **kwargs)
        return ols_elasticity(sub, controls=controls)

    out = {}
    for label, sub in df.groupby(period_col):
        out[str(label)] = _estimate(sub)
    return out


def counterfactual_backtest(
    df_holdout: pd.DataFrame,
    elasticity: float,
    price_col: str = "price",
    qty_col: str = "qty",
    cost_col: str = "cost",
    floor: float = 0.7,
    ceiling: float = 1.5,
) -> BacktestResult:
    """Compare actual profit to profit under the recommended price on holdout rows.

    For each row the recommended price comes from the same optimizer, and the
    counterfactual quantity follows the constant-elasticity curve anchored at the
    observed (price, qty): q_cf = q * (p_rec / p)^e.
    """
    p = df_holdout[price_col].to_numpy(dtype=float)
    q = df_holdout[qty_col].to_numpy(dtype=float)
    c = df_holdout[cost_col].to_numpy(dtype=float)

    actual_profit = float(np.sum((p - c) * q))

    p_rec = np.empty_like(p)
    q_cf = np.empty_like(p)
    for i in range(len(p)):
        rec = optimize_price(p[i], q[i], c[i], elasticity, floor=floor, ceiling=ceiling)
        p_rec[i] = rec.recommended_price
        q_cf[i] = q[i] * (p_rec[i] / p[i]) ** elasticity

    cf_profit = float(np.sum((p_rec - c) * q_cf))
    mean_change = float(np.mean(100.0 * (p_rec / p - 1.0)))

    return BacktestResult(actual_profit, cf_profit, len(p), mean_change)
