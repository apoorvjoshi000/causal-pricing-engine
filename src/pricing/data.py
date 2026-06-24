"""Synthetic demand data with a KNOWN ground truth elasticity.

A causal claim can never be validated on observational data alone: you only ever
see the world at the price that was actually charged, never the counterfactual.
So the correctness of this project rests on a controlled simulation. We inject a
known price elasticity and a known source of endogeneity, then check that each
estimator recovers the truth and that the naive estimator does not.

Two regimes mirror the two real reasons a naive regression of quantity on price
fails:

  make_iv_data   an UNOBSERVED demand shock drives both the price that was set and
                 the quantity sold. No amount of controlling for things you can
                 see fixes this. You need an instrument: a cost shifter that moves
                 price but does not touch demand except through price.

  make_dml_data  the confounders ARE observed (seasonality, traffic, a competitor
                 index) but they enter non-linearly. Dropping them in as linear
                 controls is not enough. Double Machine Learning with flexible
                 nuisance models removes the bias.

  make_hetero_data  elasticity itself differs by customer segment, so a single
                 average number leaves money on the table.

load_scanner_csv reads real retail scanner data (Dunnhumby "The Complete Journey"
layout) so the same estimators run on real prices once that dataset is present.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _levels(df: pd.DataFrame, cost_plus_markup: float = 1.6) -> pd.DataFrame:
    """Add price/qty levels and a plausible exogenous unit cost.

    Demand is modelled in logs (constant elasticity), so the optimizer and the
    backtest need the level versions. Unit cost is set so that the observed price
    is a cost-plus markup over cost (default 1.6x), which is how most firms below
    enterprise scale actually price: a fixed markup that ignores elasticity. That
    is deliberately suboptimal versus the elasticity-aware price, so the optimizer
    has honest, realistic headroom. Any optimizer lift reported is therefore
    conditional on this cost-plus baseline.
    """
    rng = np.random.default_rng(12345)
    df = df.copy()
    df["price"] = np.exp(df["log_price"])
    df["qty"] = np.exp(df["log_qty"])
    markup = cost_plus_markup * np.exp(0.05 * rng.standard_normal(len(df)))
    df["cost"] = df["price"] / np.clip(markup, 1.15, 3.0)
    return df


def make_iv_data(n: int = 4000, beta: float = -1.8, seed: int = 0) -> pd.DataFrame:
    """Endogeneity from an UNOBSERVED demand shock, plus a cost-shifter instrument.

    Price responds to the unobserved demand shock (the firm raises price when it
    senses high demand), which is exactly what biases the naive regression upward.
    The instrument `cost_shock` shifts price but is independent of demand, so 2SLS
    recovers the true elasticity.
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)            # cost-shifter instrument (observed)
    xi = rng.standard_normal(n)           # demand shock (UNOBSERVED confounder)
    eps_p = rng.standard_normal(n)
    eps_q = rng.standard_normal(n)

    # Price is set partly from the cost shock (relevance) and partly in response
    # to the demand shock (this is the endogeneity).
    log_p = 0.90 * z + 1.40 * xi + 0.25 * eps_p
    # Demand: the causal effect of price is beta; xi also lifts demand directly.
    log_q = 6.0 + beta * log_p + 3.50 * xi + 0.25 * eps_q

    df = pd.DataFrame({"log_price": log_p, "log_qty": log_q, "cost_shock": z})
    df = _levels(df)
    df.attrs["true_beta"] = beta
    return df


def make_dml_data(n: int = 4000, beta: float = -1.8, seed: int = 0) -> pd.DataFrame:
    """Endogeneity from OBSERVED but non-linear confounders (the DML regime).

    Three observed drivers (seasonality, store traffic, a competitor index) push
    both price and demand through non-linear functions. A naive regression, and
    even one with linear controls, stays biased. DML with flexible nuisance models
    on these same observed confounders recovers the truth.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)           # seasonality index
    x2 = rng.standard_normal(n)           # store traffic
    x3 = rng.standard_normal(n)           # competitor price index
    eps_p = rng.standard_normal(n)
    eps_q = rng.standard_normal(n)

    # Non-linear confounding: how the observables move price and demand.
    h = 0.6 * x1 + 0.5 * x2**2 + 0.5 * np.cos(x3)            # -> price
    g = 1.5 * np.sin(x1) + 0.9 * x2**2 + 0.8 * x1 * x3        # -> demand

    log_p = h + 0.50 * eps_p
    log_q = 6.0 + beta * log_p + g + 0.25 * eps_q

    df = pd.DataFrame(
        {"log_price": log_p, "log_qty": log_q, "x1": x1, "x2": x2, "x3": x3}
    )
    df = _levels(df)
    df.attrs["true_beta"] = beta
    df.attrs["controls"] = ["x1", "x2", "x3"]
    return df


def make_hetero_data(
    n_per_segment: int = 2500,
    segment_betas: dict[str, float] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Elasticity that varies by segment (the heterogeneity regime).

    Each segment gets its own true elasticity and its own observed confounders, so
    per-segment DML should recover a spread of elasticities rather than one
    average. The intuition: loyal customers are far less price sensitive.
    """
    if segment_betas is None:
        segment_betas = {"loyal": -1.1, "regular": -1.8, "deal_seeker": -2.6}

    rng = np.random.default_rng(seed)
    frames = []
    for s, b in segment_betas.items():
        x1 = rng.standard_normal(n_per_segment)
        x2 = rng.standard_normal(n_per_segment)
        x3 = rng.standard_normal(n_per_segment)
        eps_p = rng.standard_normal(n_per_segment)
        eps_q = rng.standard_normal(n_per_segment)
        h = 0.6 * x1 + 0.5 * x2**2 + 0.5 * np.cos(x3)
        g = 1.5 * np.sin(x1) + 0.9 * x2**2 + 0.8 * x1 * x3
        log_p = h + 0.50 * eps_p
        log_q = 6.0 + b * log_p + g + 0.25 * eps_q
        frames.append(
            pd.DataFrame(
                {
                    "segment": s,
                    "log_price": log_p,
                    "log_qty": log_q,
                    "x1": x1,
                    "x2": x2,
                    "x3": x3,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    df = _levels(df)
    df.attrs["segment_betas"] = segment_betas
    df.attrs["controls"] = ["x1", "x2", "x3"]
    return df


def add_holdout_period(df: pd.DataFrame, holdout_frac: float = 0.25, seed: int = 0) -> pd.DataFrame:
    """Tag a random holdout slice so the counterfactual backtest has an out window."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    mask = rng.random(len(df)) < holdout_frac
    df["period"] = np.where(mask, "holdout", "train")
    return df


SCANNER_COLUMNS = {
    "price": "SALES_VALUE",   # per Dunnhumby transaction_data layout
    "qty": "QUANTITY",
    "product": "PRODUCT_ID",
    "household": "household_key",
}


def load_scanner_csv(path: str, product_id: int | None = None) -> pd.DataFrame:
    """Load real scanner transactions (Dunnhumby "The Complete Journey" layout).

    Computes unit price = SALES_VALUE / QUANTITY and returns log_price / log_qty
    so the same estimators run unchanged. Filtering to a single product is
    recommended because elasticity is a per-product quantity.
    """
    raw = pd.read_csv(path)
    cols = SCANNER_COLUMNS
    if product_id is not None and cols["product"] in raw.columns:
        raw = raw[raw[cols["product"]] == product_id]
    raw = raw[(raw[cols["qty"]] > 0) & (raw[cols["price"]] > 0)].copy()
    raw["price"] = raw[cols["price"]] / raw[cols["qty"]]
    raw = raw[raw["price"] > 0]
    out = pd.DataFrame(
        {
            "price": raw["price"].to_numpy(),
            "qty": raw[cols["qty"]].to_numpy(),
            "log_price": np.log(raw["price"].to_numpy()),
            "log_qty": np.log(raw[cols["qty"]].to_numpy()),
        }
    )
    return out
