# Causal Pricing Decision Engine

[![CI](https://github.com/apoorvjoshi000/causal-pricing-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/apoorvjoshi000/causal-pricing-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

Estimate an **unbiased, endogeneity-corrected price elasticity of demand**, measure
how it varies by customer segment, turn it into a **profit-maximizing price**, and
validate the whole thing against a known ground truth and a counterfactual backtest.
The causal estimators (2SLS and Double Machine Learning) are written from scratch in
numpy and scikit-learn, so the package builds and runs fully offline.

## The problem it solves

Price is the single most powerful profit lever a business has. The classic result is
that a **1% improvement in price lifts operating profit by roughly 8 to 11%** for a
typical company, more than cutting cost or chasing volume. Yet below enterprise
scale almost everyone still prices by gut or cost-plus, because the data-driven
version is genuinely hard.

Here is why you cannot just fit "quantity versus price" to your sales history:
**prices were not set at random.** They were chosen in response to demand,
seasonality, and competition. In a busy season you raise price *and* sell more, so a
naive regression can conclude that higher prices cause higher sales, which is
backwards. This is **price endogeneity**, and it quietly poisons the naive elasticity
estimate. Enterprises with data-science teams correct for it with instruments and
experiments; everyone below that just guesses. Closing that gap is what this project
does.

## What makes it different

Not "I optimized prices with a demand curve" (that ignores endogeneity and is
therefore wrong), but:

> I estimated a **causal** price elasticity that corrects for endogeneity (IV / Double
> ML), found how it **varies by segment** (so pricing can be targeted), optimized
> profit against it, and **validated** it against a known truth and a counterfactual
> backtest.

The endogeneity correction is the part that is normally skipped, and it is exactly
why naive pricing fails.

## Measured highlights

All numbers come from `make report` on a synthetic market with a **known** true
elasticity of **-1.80**, so every estimate can be graded against truth. Full method
and caveats in [docs/PERF_REPORT.md](docs/PERF_REPORT.md).

| result | value |
|---|---|
| naive elasticity (biased) | **-0.06** (says price barely matters) |
| causal elasticity, IV (2SLS) | **-1.80** (recovers the truth), first-stage F = **1566** |
| causal elasticity, Double ML | **-1.73** (with linear controls only: -0.66) |
| segment elasticities recovered | loyal -1.03, regular -1.70, deal_seeker -2.47 |
| optimizer profit lift vs cost-plus baseline | **+12.1%** (closed form = numeric) |
| counterfactual backtest profit lift (holdout) | **+13.3%** |

![naive vs causal elasticity](docs/img/naive_vs_causal.png)

The naive regression would have told you demand is almost perfectly inelastic.
Pricing on that number is the expensive mistake this engine prevents.

## How it works

```
data ─┬─ ols_elasticity   naive log-log baseline (deliberately wrong)
      ├─ iv_elasticity    2SLS, isolates exogenous price variation via an instrument
      └─ dml_elasticity   cross-fitted Double ML, orthogonal to observed confounders
                │
                ├─ hetero.py     same causal estimator, run per segment
                ├─ optimize.py   inverse-elasticity markup + guarded numeric solver
                └─ backtest.py   out-of-sample stability + counterfactual profit
                        │
                        ├─ cli.py          artifacts + JSON report
                        └─ app/pricing.py  Streamlit what-if dashboard
```

Two estimators because there are two failure modes:

- **2SLS / instrumental variables** for *unobserved* confounding. When the driver of
  both price and demand is not in your data, no controls can fix it; an instrument (a
  cost shifter that moves price but not demand) isolates clean price variation. The
  first-stage F is reported, so instrument strength is auditable.
- **Double Machine Learning** for *observed but non-linear* confounding. It partials
  out confounders from both price and quantity with cross-fitted flexible models,
  then regresses the residuals. Bias in the ML nuisance models does not leak into the
  elasticity (Neyman orthogonality).

More detail and the design tradeoffs are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

| layer | choice |
|---|---|
| causal estimation | 2SLS and Double ML implemented by hand on numpy + scikit-learn |
| nuisance models (DML) | gradient-boosted trees (scikit-learn) |
| optimization | closed-form markup + `scipy.optimize` under guardrails |
| dashboard | Streamlit |
| data | synthetic market (known truth) + real scanner-CSV loader (Dunnhumby layout) |
| tests / CI | pytest + GitHub Actions |

No `econml`, no `linearmodels`. Every estimator is inspectable and the project runs
offline.

## Quickstart

```bash
pip install -r requirements.txt        # or: make install

make causal      # naive vs causal (IV + DML) elasticity, side by side
make hetero      # elasticity by segment
make optimize    # profit-maximizing price for a product
make backtest    # counterfactual profit on a holdout period
make report      # run everything, write charts + out/report.json
make app         # launch the Streamlit what-if dashboard
```

Run on real data instead of the synthetic market:

```bash
python -m pricing.cli naive --data data/transactions.csv --product 1029743
```

(The loader expects the Dunnhumby "The Complete Journey" transaction layout and
computes unit price = sales value / quantity.)

## Tests

```bash
make test
```

The suite is the project's honesty check, not a formality. It asserts that the causal
estimators **recover the known true elasticity** while the naive estimator visibly
fails, that per-segment elasticities track their true values and keep their ordering,
that the numeric optimizer matches the closed-form markup, and that the backtest is
coherent. CI runs the same suite on every push.

## Benchmarks and validation

See [docs/PERF_REPORT.md](docs/PERF_REPORT.md) for the full table, charts, machine
specs, and an honest separation of what is proven (the estimators recover truth) from
what is conditional (the optimizer and backtest numbers depend on the modelled
cost-plus baseline and the demand curve holding out of sample, with no competitor
reaction). A real rollout still needs a live price A/B test, which the engine is
built to feed.

## License

MIT, see [LICENSE](LICENSE).
