"""Streamlit pricing what-if dashboard.

Run with:  streamlit run app/pricing.py

Pick a price and see predicted demand, revenue, and profit on the estimated
constant-elasticity curve, with the optimizer's recommended price marked. The
elasticity behind it is the causal (IV / DML) estimate, not the naive one, and the
naive-vs-causal gap is shown up front so the "why this matters" is never lost.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pricing import data as datamod  # noqa: E402
from pricing.estimators import dml_elasticity, iv_elasticity, ols_elasticity  # noqa: E402
from pricing.hetero import heterogeneous_elasticity  # noqa: E402
from pricing.optimize import optimize_price, profit_curve  # noqa: E402


@st.cache_data(show_spinner=False)
def load_iv():
    df = datamod.make_iv_data()
    naive = ols_elasticity(df).estimate
    iv = iv_elasticity(df, instruments=["cost_shock"])
    return df, naive, iv


@st.cache_data(show_spinner=False)
def load_segments():
    df = datamod.make_hetero_data()
    het = heterogeneous_elasticity(df, method="dml", controls=df.attrs["controls"])
    return het.to_frame(), df.attrs["segment_betas"]


st.set_page_config(page_title="Causal Pricing Engine", layout="wide")
st.title("Causal Pricing Decision Engine")
st.caption(
    "Endogeneity-corrected price elasticity (IV / Double ML), heterogeneous by "
    "segment, turned into a profit-maximizing price."
)

df, naive, iv = load_iv()
truth = df.attrs["true_beta"]

c1, c2, c3 = st.columns(3)
c1.metric("Naive elasticity", f"{naive:+.2f}", help="log-log OLS, biased by endogeneity")
c2.metric("Causal elasticity (IV)", f"{iv.estimate:+.2f}", help=f"first-stage F = {iv.extra['first_stage_F']:.0f}")
c3.metric("Bias removed", f"{abs(naive - iv.estimate):.2f}", help="how far the naive number was off")

st.info(
    f"The naive regression says elasticity is {naive:+.2f} (almost no price "
    f"sensitivity). Correcting for endogeneity with an instrument gives "
    f"{iv.estimate:+.2f}. Pricing on the naive number would be a serious mistake.",
    icon="!",
)

st.subheader("Pricing what-if")
left, right = st.columns([1, 2])
with left:
    current_price = float(df["price"].median())
    current_qty = float(df["qty"].median())
    unit_cost = st.slider("Unit cost", 0.2, float(current_price) * 0.95, float(df["cost"].median()), 0.01)
    floor = st.slider("Price floor (x current)", 0.5, 1.0, 0.7, 0.05)
    ceiling = st.slider("Price ceiling (x current)", 1.0, 2.5, 1.5, 0.05)
    price = st.slider(
        "Set a price",
        float(0.6 * current_price),
        float(1.8 * current_price),
        float(current_price),
        0.01,
    )

    rec = optimize_price(current_price, current_qty, unit_cost, iv.estimate, floor=floor, ceiling=ceiling)
    a = current_qty / current_price**iv.estimate
    q = a * price**iv.estimate
    profit = (price - unit_cost) * q
    st.metric("Predicted demand", f"{q:,.0f}")
    st.metric("Predicted profit", f"{profit:,.0f}")
    st.metric(
        "Recommended price",
        f"{rec.recommended_price:.2f}",
        f"{rec.price_change_pct:+.1f}% vs current, profit {rec.profit_lift_pct:+.1f}%",
    )

with right:
    curve = profit_curve(current_price, current_qty, unit_cost, iv.estimate, n=80, span=(0.6, 1.8))
    chart = pd.DataFrame({"price": curve[:, 0], "profit": curve[:, 3]}).set_index("price")
    st.line_chart(chart)

st.subheader("Elasticity by segment (causal, Double ML)")
seg_frame, seg_truth = load_segments()
st.caption("Loyal customers are far less price sensitive, so they can carry a higher price.")
st.dataframe(seg_frame, use_container_width=True)

st.caption(
    "Demo runs on a synthetic market with a known true elasticity so the estimates "
    "can be checked against truth. Point the loader at a real scanner CSV "
    "(Dunnhumby layout) to run on real prices."
)
