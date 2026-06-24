# Architecture

The engine answers one question end to end: **what price maximizes profit, and how
much can we trust that answer?** It does so in four stages, each a small, testable
module under `src/pricing/`.

```
                    real scanner CSV ──┐
 synthetic market ──────────────────┐  │
 (known elasticity, injected        │  │
  endogeneity)                      ▼  ▼
                              ┌─────────────┐
                              │   data.py   │  log price, log qty, instrument,
                              └──────┬──────┘  observed confounders, unit cost
                                     │
              ┌──────────────────────┼──────────────────────┐
              ▼                      ▼                       ▼
       ols_elasticity          iv_elasticity           dml_elasticity
       (naive baseline)        (2SLS + first-stage F)  (cross-fitted, orthogonal)
              │                      │                       │
              └──────────────────────┴───────────┬───────────┘
                                                  ▼
                                            hetero.py
                                  (per-segment causal elasticity)
                                                  │
                                                  ▼
                                            optimize.py
                                 (closed-form markup + guarded numeric)
                                                  │
                                                  ▼
                                            backtest.py
                          (out-of-sample stability + counterfactual profit)
                                                  │
                                     ┌────────────┴────────────┐
                                     ▼                         ▼
                                  cli.py                  app/pricing.py
                            (artifacts + JSON)         (Streamlit what-if)
```

## Why this shape

**The estimation is the hard part, so it is isolated and proven.** A pricing
recommendation is only as good as the elasticity behind it, and the elasticity is
exactly where naive analyses go wrong. So the three estimators live in one module
with a shared `ElasticityResult` type, and the test suite checks them against a
known truth rather than asserting they work.

**Two estimators, because there are two different failure modes.**

- **2SLS / instrumental variables** handles *unobserved* confounding. When the
  thing that drives both price and demand (a demand shock) is not in the data, no
  set of controls can fix it. An instrument, a cost shifter that moves price but
  not demand, isolates clean price variation. The first-stage F is reported so
  instrument strength is auditable, not assumed.
- **Double Machine Learning** handles *observed but non-linear* confounding. The
  confounders are in the data, but adding them as linear controls is not enough.
  DML fits flexible models for `E[qty | X]` and `E[price | X]`, takes residuals
  with cross-fitting, and regresses one on the other. The Neyman-orthogonal moment
  means the elasticity is first-order insensitive to errors in those ML models.

**Heterogeneity is just the causal estimator applied per segment.** Reusing the
same orthogonalized estimator within each segment keeps every per-segment number
unbiased, instead of reporting raw, confounded per-segment correlations.

**The optimizer has a closed form and a numeric solver, and they check each
other.** Constant-elasticity demand gives the textbook inverse-elasticity markup
in closed form; the guarded numeric solver reproduces it when the guardrails do not
bind, which is the correctness test, and takes over when a price floor or ceiling
does bind.

**Validation is built in, not bolted on.** `backtest.py` re-estimates the
elasticity on a holdout period (does it hold up out of sample?) and runs a
counterfactual: replay the holdout at the recommended price and compare profit. The
counterfactual is explicitly model-based and conditional on the estimated demand
curve, which is stated wherever its number appears.

## Data and honesty

Causal effects cannot be validated on observational data alone, because the
counterfactual is never observed. The default dataset is therefore a synthetic
market with a **known** elasticity and a **known** source of endogeneity, so the
estimators can be graded against ground truth. `data.load_scanner_csv` reads real
retail scanner data (Dunnhumby "The Complete Journey" layout) so the identical
estimators run on real prices once that dataset is downloaded locally.
