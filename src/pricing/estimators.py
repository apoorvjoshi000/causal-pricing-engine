"""Elasticity estimators, implemented from scratch.

Three ways to put a number on "if price goes up 1%, how much does quantity fall":

  ols_elasticity   the naive log-log regression. Fast, and wrong whenever price is
                   endogenous. Kept as the deliberately-wrong baseline so the gap
                   to the causal estimate is visible.

  iv_elasticity    two-stage least squares. Uses an instrument (a cost shifter) to
                   isolate the part of price variation that is unrelated to demand,
                   then reads the elasticity off that. Reports the first-stage F so
                   instrument strength is auditable.

  dml_elasticity   Double / debiased Machine Learning (Chernozhukov et al.).
                   Flexibly partials out observed confounders from both price and
                   quantity with cross-fitted ML models, then regresses the
                   residuals. Neyman-orthogonal, so regularization bias in the
                   nuisance models does not leak into the elasticity.

Everything is plain numpy plus scikit-learn for the DML nuisance models. No econml,
no linearmodels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold

Z_975 = 1.959964  # normal quantile for a 95% CI


@dataclass
class ElasticityResult:
    method: str
    estimate: float
    std_error: float
    ci_low: float
    ci_high: float
    n: int
    extra: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"{self.method:>14}: elasticity = {self.estimate:+.3f} "
            f"(se {self.std_error:.3f}, 95% CI [{self.ci_low:+.3f}, {self.ci_high:+.3f}], n={self.n})"
        )


def _design(df: pd.DataFrame, cols: list[str] | None) -> np.ndarray:
    """Build a matrix from the given columns with a leading intercept."""
    n = len(df)
    parts = [np.ones((n, 1))]
    if cols:
        parts.append(df[cols].to_numpy(dtype=float))
    return np.hstack(parts)


def _ols_fit(y: np.ndarray, X: np.ndarray, robust: bool = True):
    """Ordinary least squares with HC1 robust covariance by default."""
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    n, k = X.shape
    if robust:
        meat = (X * resid[:, None]).T @ (X * resid[:, None])
        cov = XtX_inv @ meat @ XtX_inv * (n / (n - k))
    else:
        sigma2 = float(resid @ resid) / (n - k)
        cov = sigma2 * XtX_inv
    return beta, cov, resid


def ols_elasticity(
    df: pd.DataFrame,
    qty: str = "log_qty",
    price: str = "log_price",
    controls: list[str] | None = None,
    robust: bool = True,
) -> ElasticityResult:
    """Naive (or linear-control) log-log elasticity. The deliberately-wrong baseline."""
    y = df[qty].to_numpy(dtype=float)
    X = np.hstack([df[[price]].to_numpy(dtype=float), _design(df, controls)])
    beta, cov, _ = _ols_fit(y, X, robust=robust)
    est = float(beta[0])
    se = float(np.sqrt(cov[0, 0]))
    label = "ols" if not controls else "ols+controls"
    return ElasticityResult(label, est, se, est - Z_975 * se, est + Z_975 * se, len(df))


def iv_elasticity(
    df: pd.DataFrame,
    qty: str = "log_qty",
    price: str = "log_price",
    instruments: list[str] | None = None,
    controls: list[str] | None = None,
    robust: bool = True,
) -> ElasticityResult:
    """Two-stage least squares elasticity with a first-stage F diagnostic.

    X = [price, controls, const] is the structural design; Z replaces price with
    the instruments. beta = (X' P_Z X)^-1 X' P_Z y where P_Z is the projection onto
    Z. Standard errors use the structural residuals (price, not its projection).
    """
    if not instruments:
        raise ValueError("iv_elasticity needs at least one instrument")

    y = df[qty].to_numpy(dtype=float)
    p = df[[price]].to_numpy(dtype=float)
    ctrl = _design(df, controls)                 # includes the intercept
    X = np.hstack([p, ctrl])                       # endogenous price + exogenous
    Z = np.hstack([df[instruments].to_numpy(dtype=float), ctrl])  # instruments + exogenous

    # Project X onto Z (first stage applied to every column of X).
    Pz_X = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    A = Pz_X.T @ X
    beta = np.linalg.solve(A, Pz_X.T @ y)
    resid = y - X @ beta
    n, k = X.shape

    XhXh_inv = np.linalg.inv(Pz_X.T @ Pz_X)
    if robust:
        meat = (Pz_X * resid[:, None]).T @ (Pz_X * resid[:, None])
        cov = XhXh_inv @ meat @ XhXh_inv * (n / (n - k))
    else:
        sigma2 = float(resid @ resid) / (n - k)
        cov = sigma2 * XhXh_inv

    est = float(beta[0])
    se = float(np.sqrt(cov[0, 0]))

    f_stat = _first_stage_f(df, price, instruments, controls)
    return ElasticityResult(
        "iv (2sls)",
        est,
        se,
        est - Z_975 * se,
        est + Z_975 * se,
        n,
        extra={"first_stage_F": f_stat, "instruments": list(instruments)},
    )


def _first_stage_f(
    df: pd.DataFrame,
    price: str,
    instruments: list[str],
    controls: list[str] | None,
) -> float:
    """F statistic for the excluded instruments in the first stage.

    Compares the restricted first stage (controls only) to the unrestricted one
    (controls + instruments). F well above 10 means the instruments are strong.
    """
    p = df[price].to_numpy(dtype=float)
    Z_full = np.hstack([df[instruments].to_numpy(dtype=float), _design(df, controls)])
    Z_restr = _design(df, controls)

    _, _, r_full = _ols_fit(p, Z_full, robust=False)
    _, _, r_restr = _ols_fit(p, Z_restr, robust=False)
    rss_u = float(r_full @ r_full)
    rss_r = float(r_restr @ r_restr)
    q = len(instruments)
    n, k = Z_full.shape
    return ((rss_r - rss_u) / q) / (rss_u / (n - k))


def dml_elasticity(
    df: pd.DataFrame,
    qty: str = "log_qty",
    price: str = "log_price",
    controls: list[str] | None = None,
    n_folds: int = 5,
    learner=None,
    seed: int = 0,
) -> ElasticityResult:
    """Double Machine Learning elasticity (partialling-out, cross-fitted).

    For each fold: fit E[qty | X] and E[price | X] on the other folds with a
    flexible model, then take residuals on the held-out fold. The elasticity is the
    slope of the regression of the quantity residual on the price residual. Because
    both are orthogonalized against X, bias from the nuisance models cancels to
    first order.
    """
    if not controls:
        raise ValueError("dml_elasticity needs observed confounders to control for")

    y = df[qty].to_numpy(dtype=float)
    t = df[price].to_numpy(dtype=float)
    X = df[controls].to_numpy(dtype=float)
    n = len(df)

    if learner is None:
        def learner():
            return GradientBoostingRegressor(
                n_estimators=300, max_depth=3, learning_rate=0.1, random_state=seed
            )

    y_res = np.empty(n)
    t_res = np.empty(n)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for train_idx, test_idx in kf.split(X):
        m_y = learner().fit(X[train_idx], y[train_idx])
        m_t = learner().fit(X[train_idx], t[train_idx])
        y_res[test_idx] = y[test_idx] - m_y.predict(X[test_idx])
        t_res[test_idx] = t[test_idx] - m_t.predict(X[test_idx])

    # Final stage: slope of y_res on t_res through the origin.
    denom = float(t_res @ t_res)
    est = float(t_res @ y_res) / denom

    # Influence-function (sandwich) standard error.
    eps = y_res - est * t_res
    psi = t_res * eps
    var = float(psi @ psi) / (denom**2)
    se = float(np.sqrt(var))

    return ElasticityResult(
        "dml",
        est,
        se,
        est - Z_975 * se,
        est + Z_975 * se,
        n,
        extra={"n_folds": n_folds},
    )
