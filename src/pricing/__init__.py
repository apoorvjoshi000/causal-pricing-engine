"""Causal Pricing Decision Engine.

Estimate an unbiased (endogeneity corrected) price elasticity of demand, measure
how it varies across segments, turn it into a profit maximizing price, and
validate the whole thing against a known ground truth and a counterfactual
backtest.

The estimators (2SLS and Double Machine Learning) are implemented from scratch on
top of numpy and scikit-learn so every line is inspectable and the package builds
and runs fully offline.
"""

__all__ = [
    "data",
    "estimators",
    "hetero",
    "optimize",
    "backtest",
]
