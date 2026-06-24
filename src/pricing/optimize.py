"""Turn an elasticity into a profit-maximizing price.

Constant-elasticity demand is q(p) = A * p^e. Profit is (p - c) * q(p). For e < -1
there is a closed-form optimal price, the textbook inverse-elasticity markup:

    p* = c * e / (e + 1)

which says the more elastic (more negative) demand is, the thinner the markup. We
also solve it numerically under business guardrails (a price floor and ceiling
expressed as multiples of the current price), and the two agree when the guardrails
do not bind, which is the sanity check that the optimizer is correct.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass
class PriceRecommendation:
    current_price: float
    recommended_price: float
    unit_cost: float
    elasticity: float
    current_profit: float
    recommended_profit: float

    @property
    def price_change_pct(self) -> float:
        return 100.0 * (self.recommended_price / self.current_price - 1.0)

    @property
    def profit_lift_pct(self) -> float:
        if self.current_profit == 0:
            return float("nan")
        return 100.0 * (self.recommended_profit / self.current_profit - 1.0)


def optimal_price_closed_form(cost: float, elasticity: float) -> float:
    """Inverse-elasticity markup. Requires elastic demand (elasticity < -1)."""
    e = float(elasticity)
    if e >= -1.0:
        raise ValueError(
            f"closed form needs elasticity < -1 (got {e:.3f}); demand is inelastic, "
            "so unconstrained profit rises without bound and a guardrail must bind"
        )
    return cost * e / (e + 1.0)


def _demand_scale(current_price: float, current_qty: float, elasticity: float) -> float:
    """Calibrate A in q = A p^e so the curve passes through the observed point."""
    return current_qty / (current_price**elasticity)


def optimize_price(
    current_price: float,
    current_qty: float,
    unit_cost: float,
    elasticity: float,
    floor: float = 0.7,
    ceiling: float = 1.5,
) -> PriceRecommendation:
    """Profit-maximizing price within [floor, ceiling] multiples of current price."""
    a = _demand_scale(current_price, current_qty, elasticity)

    def profit(p: float) -> float:
        return (p - unit_cost) * a * p**elasticity

    lo = floor * current_price
    hi = ceiling * current_price
    res = minimize_scalar(lambda p: -profit(p), bounds=(lo, hi), method="bounded")
    p_star = float(res.x)

    return PriceRecommendation(
        current_price=current_price,
        recommended_price=p_star,
        unit_cost=unit_cost,
        elasticity=elasticity,
        current_profit=profit(current_price),
        recommended_profit=profit(p_star),
    )


def profit_curve(
    current_price: float,
    current_qty: float,
    unit_cost: float,
    elasticity: float,
    n: int = 60,
    span: tuple[float, float] = (0.6, 1.6),
) -> np.ndarray:
    """Sample (price, demand, revenue, profit) over a band for plotting."""
    a = _demand_scale(current_price, current_qty, elasticity)
    prices = np.linspace(span[0] * current_price, span[1] * current_price, n)
    qty = a * prices**elasticity
    revenue = prices * qty
    profit = (prices - unit_cost) * qty
    return np.column_stack([prices, qty, revenue, profit])
