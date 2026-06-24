"""Per-segment elasticities must track the known per-segment truth and preserve
their ordering (loyal less elastic than deal seekers).
"""

from pricing.data import make_hetero_data
from pricing.hetero import heterogeneous_elasticity


def test_segment_elasticities_recovered_and_ordered():
    df = make_hetero_data(n_per_segment=4000, seed=5)
    truth = df.attrs["segment_betas"]
    het = heterogeneous_elasticity(df, method="dml", controls=df.attrs["controls"], seed=5)

    by = het.by_segment
    assert set(by) == set(truth)

    # Each segment recovered within tolerance of its own true elasticity.
    for seg, true_b in truth.items():
        assert abs(by[seg].estimate - true_b) < 0.2, (seg, by[seg].estimate, true_b)

    # Ordering preserved: loyal is least elastic, deal_seeker most.
    assert by["loyal"].estimate > by["regular"].estimate > by["deal_seeker"].estimate

    # The spread is a real targeting opportunity, not noise.
    lo, hi = het.spread
    assert hi - lo > 1.0
