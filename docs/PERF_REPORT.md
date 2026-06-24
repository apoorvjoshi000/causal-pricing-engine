# Performance and validation report

All numbers below are produced by `make report` (`python -m pricing.cli all`) on the
built-in synthetic market and are fully reproducible. Because the data is synthetic,
the **true** elasticity is known, which is the whole point: it lets every estimate be
graded against ground truth rather than asserted.

- **Machine:** Apple M1, Python 3.13
- **Reproduce:** `make report` then read `out/report.json` (charts in `out/*.png`)
- **Seed:** 0 (default); results are deterministic

## 1. Recovering a known elasticity (the headline)

True elasticity in both regimes: **-1.80**.

### Regime 1: unobserved demand shock, instrument available (2SLS)

| estimator | elasticity | note |
|---|---|---|
| naive log-log OLS | **-0.06** | biased almost to zero by endogeneity |
| IV (2SLS) | **-1.80** | recovers the truth |
| true | -1.80 | |

- First-stage F = **1566** (>10 means a strong instrument).
- The naive number says price barely matters. Pricing on it would be a serious
  error; the bias removed is **1.74** elasticity units.

### Regime 2: observed but non-linear confounders (Double ML)

| estimator | elasticity | note |
|---|---|---|
| naive log-log OLS | **-0.52** | biased |
| OLS + linear controls | **-0.66** | controls help but confounding is non-linear, bias remains |
| Double ML | **-1.73** | flexible nuisances recover the truth |
| true | -1.80 | |

This is the case for DML over "just add controls": the linear-control estimate is
still off by more than 1.1 in elasticity units, DML is within 0.07.

![naive vs causal](img/naive_vs_causal.png)

## 2. Heterogeneous elasticity by segment (per-segment Double ML)

| segment | estimated | true |
|---|---|---|
| loyal | **-1.03** | -1.1 |
| regular | **-1.70** | -1.8 |
| deal_seeker | **-2.47** | -2.6 |

Every segment is recovered within ~0.15, the ordering is preserved, and the spread
(loyal customers roughly 2.4x less price-sensitive than deal seekers) is the
targeted-pricing opportunity.

![elasticity by segment](img/elasticity_by_segment.png)

## 3. Profit optimization

Using the causal elasticity (-1.80) and a current price set by a typical **cost-plus
1.6x markup** baseline:

| quantity | value |
|---|---|
| unit cost | 0.63 |
| current price | 1.01 |
| recommended price | **1.41** (+39.5%) |
| modelled profit lift | **+12.1%** |
| closed-form optimum | 1.41 (numeric solver agrees) |

The closed-form inverse-elasticity markup and the guarded numeric optimizer agree to
within 1%, which is the optimizer correctness check.

![profit curve](img/profit_curve.png)

## 4. Validation

**Out-of-sample stability (IV elasticity, train vs holdout):**

| window | elasticity |
|---|---|
| train | -1.78 |
| holdout | -1.89 |

The estimate is stable across an unseen period, which is evidence it is a structural
quantity rather than an artifact of one window.

**Counterfactual backtest** (1014 holdout rows, replayed at the recommended price):
profit lift **+13.3%**, mean price change +42%.

## Honesty and caveats

- The estimator accuracy claims (sections 1 and 2) are the strongest results: the
  truth is known and recovered, with the naive estimator visibly failing.
- The optimizer and backtest numbers (sections 3 and 4) are **conditional on the
  modelled cost-plus baseline and on the estimated constant-elasticity demand curve
  holding on the holdout, with no competitor reaction.** They are evidence that the
  approach pays off, not a guaranteed outcome. A real rollout still needs a live
  price A/B test, which the engine is designed to feed.
- An instrument is only valid if it shifts price without affecting demand except
  through price. On real data this is an assumption to defend, not a fact; the
  first-stage F covers strength but not the exclusion restriction.
