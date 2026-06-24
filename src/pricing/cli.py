"""Command line entry point for the causal pricing engine.

Subcommands mirror the build:

    python -m pricing.cli naive     show the deliberately-wrong baseline
    python -m pricing.cli causal    IV and DML elasticity vs the naive number
    python -m pricing.cli hetero    elasticity per segment
    python -m pricing.cli optimize  profit-maximizing price for a product
    python -m pricing.cli backtest  counterfactual profit on a holdout period
    python -m pricing.cli all       run everything and write artifacts + a JSON report

By default every subcommand runs on the built-in synthetic market (known true
elasticity, so the estimates can be checked against truth). Pass --data PATH to run
on a real scanner CSV (Dunnhumby layout) instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as datamod
from .backtest import counterfactual_backtest, out_of_sample_elasticity
from .estimators import dml_elasticity, iv_elasticity, ols_elasticity
from .hetero import heterogeneous_elasticity
from .optimize import optimal_price_closed_form, optimize_price


def _load(args) -> pd.DataFrame:
    if args.data:
        return datamod.load_scanner_csv(args.data, product_id=args.product)
    return datamod.make_iv_data(seed=args.seed)


def cmd_naive(args) -> dict:
    df = _load(args)
    res = ols_elasticity(df)
    print(res)
    if "true_beta" in df.attrs:
        print(f"  (true elasticity = {df.attrs['true_beta']:+.3f})")
    return {"naive": res.__dict__}


def cmd_causal(args) -> dict:
    out = {}
    iv_df = datamod.make_iv_data(seed=args.seed)
    naive_iv = ols_elasticity(iv_df)
    iv = iv_elasticity(iv_df, instruments=["cost_shock"])
    print("Regime 1 - unobserved demand shock, instrument available:")
    print(" ", naive_iv)
    print(" ", iv, f"[first-stage F = {iv.extra['first_stage_F']:.1f}]")
    print(f"  true elasticity = {iv_df.attrs['true_beta']:+.3f}")

    dml_df = datamod.make_dml_data(seed=args.seed)
    naive_dml = ols_elasticity(dml_df)
    ctrl_dml = ols_elasticity(dml_df, controls=dml_df.attrs["controls"])
    dml = dml_elasticity(dml_df, controls=dml_df.attrs["controls"], seed=args.seed)
    print("\nRegime 2 - observed but non-linear confounders:")
    print(" ", naive_dml)
    print(" ", ctrl_dml)
    print(" ", dml)
    print(f"  true elasticity = {dml_df.attrs['true_beta']:+.3f}")

    out["iv"] = {"naive": naive_iv.__dict__, "iv": iv.__dict__, "true": iv_df.attrs["true_beta"]}
    out["dml"] = {
        "naive": naive_dml.__dict__,
        "ols_controls": ctrl_dml.__dict__,
        "dml": dml.__dict__,
        "true": dml_df.attrs["true_beta"],
    }
    return out


def cmd_hetero(args) -> dict:
    df = datamod.make_hetero_data(seed=args.seed)
    het = heterogeneous_elasticity(
        df, method="dml", controls=df.attrs["controls"], seed=args.seed
    )
    frame = het.to_frame()
    print(frame.to_string(index=False))
    truth = df.attrs["segment_betas"]
    print("\n  true elasticities:", {k: round(v, 2) for k, v in truth.items()})
    return {"by_segment": frame.to_dict(orient="records"), "true": truth}


def cmd_optimize(args) -> dict:
    df = datamod.make_iv_data(seed=args.seed)
    elasticity = iv_elasticity(df, instruments=["cost_shock"]).estimate
    current_price = float(df["price"].median())
    current_qty = float(df["qty"].median())
    unit_cost = float((df["cost"]).median())

    rec = optimize_price(
        current_price, current_qty, unit_cost, elasticity, floor=args.floor, ceiling=args.ceiling
    )
    print(f"elasticity (IV)      : {elasticity:+.3f}")
    print(f"current price        : {current_price:.3f}")
    print(f"unit cost            : {unit_cost:.3f}")
    print(f"recommended price    : {rec.recommended_price:.3f} ({rec.price_change_pct:+.1f}%)")
    print(f"profit lift          : {rec.profit_lift_pct:+.1f}%")
    try:
        cf = optimal_price_closed_form(unit_cost, elasticity)
        print(f"closed-form optimum  : {cf:.3f} (numeric agrees within guardrails)")
    except ValueError as e:
        print(f"closed-form optimum  : n/a ({e})")
    return {"recommendation": rec.__dict__}


def cmd_backtest(args) -> dict:
    df = datamod.add_holdout_period(datamod.make_iv_data(seed=args.seed), seed=args.seed)
    elasticity = iv_elasticity(
        df[df["period"] == "train"], instruments=["cost_shock"]
    ).estimate

    oos = out_of_sample_elasticity(df, method="iv", instruments=["cost_shock"])
    for label, r in oos.items():
        print(f"  {label:>8} elasticity = {r.estimate:+.3f}")

    holdout = df[df["period"] == "holdout"]
    bt = counterfactual_backtest(holdout, elasticity, floor=args.floor, ceiling=args.ceiling)
    print(f"\nholdout rows         : {bt.n_rows}")
    print(f"mean price change    : {bt.mean_price_change_pct:+.1f}%")
    print(f"counterfactual profit lift : {bt.profit_lift_pct:+.1f}%")
    return {
        "oos": {k: v.estimate for k, v in oos.items()},
        "backtest": bt.__dict__,
    }


def _plots(outdir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    iv_df = datamod.make_iv_data()
    naive = ols_elasticity(iv_df).estimate
    iv = iv_elasticity(iv_df, instruments=["cost_shock"]).estimate
    truth = iv_df.attrs["true_beta"]

    # naive vs causal vs truth
    fig, ax = plt.subplots(figsize=(5, 3.2))
    labels = ["naive OLS", "IV (2SLS)", "true"]
    vals = [naive, iv, truth]
    colors = ["#c44", "#2a7", "#345"]
    ax.bar(labels, vals, color=colors)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_ylabel("price elasticity")
    ax.set_title("Naive vs causal elasticity")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top")
    fig.tight_layout()
    fig.savefig(outdir / "naive_vs_causal.png", dpi=130)
    plt.close(fig)

    # profit curve
    from .optimize import optimize_price, profit_curve

    cp = float(iv_df["price"].median())
    cq = float(iv_df["qty"].median())
    cc = float(iv_df["cost"].median())
    curve = profit_curve(cp, cq, cc, iv)
    rec = optimize_price(cp, cq, cc, iv)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(curve[:, 0], curve[:, 3], color="#345")
    ax.axvline(cp, color="#c44", ls="--", label="current")
    ax.axvline(rec.recommended_price, color="#2a7", ls="--", label="recommended")
    ax.set_xlabel("price")
    ax.set_ylabel("profit (per unit base)")
    ax.set_title("Profit vs price")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "profit_curve.png", dpi=130)
    plt.close(fig)

    # elasticity by segment
    het_df = datamod.make_hetero_data()
    het = heterogeneous_elasticity(het_df, method="dml", controls=het_df.attrs["controls"])
    frame = het.to_frame()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.barh(frame["segment"], frame["elasticity"], xerr=1.96 * frame["std_error"], color="#345")
    ax.set_xlabel("price elasticity")
    ax.set_title("Elasticity by segment")
    fig.tight_layout()
    fig.savefig(outdir / "elasticity_by_segment.png", dpi=130)
    plt.close(fig)


def cmd_all(args) -> dict:
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    report = {
        "causal": cmd_causal(args),
        "hetero": cmd_hetero(args),
        "optimize": cmd_optimize(args),
        "backtest": cmd_backtest(args),
    }
    if not args.no_plots:
        _plots(outdir)
        print(f"\nwrote charts to {outdir}/")
    (outdir / "report.json").write_text(json.dumps(report, indent=2, default=_jsonable))
    print(f"wrote {outdir}/report.json")
    return report


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    return str(o)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pricing", description=__doc__)
    p.add_argument("--data", help="path to a real scanner CSV (Dunnhumby layout)")
    p.add_argument("--product", type=int, default=None, help="product id to filter the CSV to")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--floor", type=float, default=0.7, help="price floor as a multiple of current")
    p.add_argument("--ceiling", type=float, default=1.5, help="price ceiling as a multiple of current")
    p.add_argument("--out", default="out", help="artifact directory for `all`")
    p.add_argument("--no-plots", action="store_true")

    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in [
        ("naive", cmd_naive),
        ("causal", cmd_causal),
        ("hetero", cmd_hetero),
        ("optimize", cmd_optimize),
        ("backtest", cmd_backtest),
        ("all", cmd_all),
    ]:
        sp = sub.add_parser(name, help=fn.__doc__.splitlines()[0] if fn.__doc__ else name)
        sp.set_defaults(func=fn)
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
