"""Heterogeneous elasticity: how price sensitivity varies across segments.

A single average elasticity prices everyone the same and leaves money on the
table. Different segments respond differently, so we estimate a causal elasticity
*within* each segment. Running the same orthogonalized Double ML estimator per
segment keeps every per-segment number unbiased (rather than a raw, confounded
per-segment correlation), and the spread of the results is the targeting
opportunity.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .estimators import ElasticityResult, dml_elasticity, iv_elasticity


@dataclass
class HeterogeneityResult:
    by_segment: dict[str, ElasticityResult]

    @property
    def spread(self) -> tuple[float, float]:
        ests = [r.estimate for r in self.by_segment.values()]
        return (min(ests), max(ests))

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for seg, r in self.by_segment.items():
            rows.append(
                {
                    "segment": seg,
                    "elasticity": r.estimate,
                    "std_error": r.std_error,
                    "ci_low": r.ci_low,
                    "ci_high": r.ci_high,
                    "n": r.n,
                }
            )
        return pd.DataFrame(rows).sort_values("elasticity").reset_index(drop=True)


def heterogeneous_elasticity(
    df: pd.DataFrame,
    segment_col: str = "segment",
    method: str = "dml",
    controls: list[str] | None = None,
    instruments: list[str] | None = None,
    min_rows: int = 200,
    **kwargs,
) -> HeterogeneityResult:
    """Estimate a causal elasticity per segment with the chosen causal method."""
    by_segment: dict[str, ElasticityResult] = {}
    for seg, g in df.groupby(segment_col):
        if len(g) < min_rows:
            continue
        if method == "dml":
            res = dml_elasticity(g, controls=controls, **kwargs)
        elif method == "iv":
            res = iv_elasticity(g, instruments=instruments, controls=controls, **kwargs)
        else:
            raise ValueError(f"unknown method {method!r}")
        by_segment[str(seg)] = res
    return HeterogeneityResult(by_segment)
