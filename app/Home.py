"""Dashboard entry point — problem framing and headline results."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from components import (
    PRIMARY,
    SERIES,
    STATUS,
    configure_page,
    load_comparison,
    load_engineered,
    load_metadata,
    load_metrics,
    missing_artifacts_notice,
    money,
    page_header,
    section,
    plotly_layout,
    sidebar_about,
    style_bars,
    load_test_predictions,
)
from src import config as cfg
from src import modeling

configure_page("Overview", "📈")
sidebar_about()

page_header(
    "Marketing Campaign — Response Prediction",
    "Who is worth contacting in the next campaign, and what that targeting is worth.",
    icon="📈",
)

if missing_artifacts_notice():
    st.stop()

metrics = load_metrics()
metadata = load_metadata()
engineered = load_engineered()
test = metrics.get("test", {})

# --------------------------------------------------------------------------- #
# The business problem
# --------------------------------------------------------------------------- #
st.markdown(
    "A supermarket ran five campaigns and recorded who responded to the latest "
    "one. Only **15% did**, while every contact costs **$3** and every response "
    "returns **$11** — so blanket contact loses money by construction. The model "
    "exists to spend that budget only where it can come back."
)

# --------------------------------------------------------------------------- #
# The headline: targeting versus contacting everyone
#
# Computed live from the held-out predictions rather than read out of
# metrics.json, so the two economics controls below actually move the chart.
# --------------------------------------------------------------------------- #
section(
    "What the targeting is worth",
    "Measured on the 560 held-out customers the model never saw during "
    "training. Change the economics and every number below follows.",
    icon="💰",
)

predictions = load_test_predictions()
if predictions.empty:
    st.warning("Run `python scripts/train.py` to populate the held-out predictions.")
else:
    y_true = predictions["y_true"].to_numpy()
    y_proba = predictions["y_proba"].to_numpy()

    knobs = st.columns([1, 1, 2])
    cost = knobs[0].number_input(
        "Cost per contact (USD)", 0.5, 50.0, float(cfg.Z_COST_CONTACT), 0.5,
        help="The dataset ships this as the constant column Z_CostContact.",
    )
    revenue = knobs[1].number_input(
        "Revenue per response (USD)", 1.0, 500.0, float(cfg.Z_REVENUE), 1.0,
        help="The dataset ships this as the constant column Z_Revenue.",
    )

    curve = modeling.threshold_curve(y_true, y_proba, cost=cost, revenue=revenue)
    best = curve.loc[curve["profit"].idxmax()]
    at_default = curve.iloc[(curve["threshold"] - 0.50).abs().argmin()]
    blanket = modeling.campaign_economics(
        tp=int(y_true.sum()), fp=int((1 - y_true).sum()), cost=cost, revenue=revenue
    )["profit"]
    targeted = float(at_default["profit"])
    optimal = float(best["profit"])

    left, middle, right = st.columns(3)
    left.metric(
        "Contact everyone",
        money(blanket),
        delta="loses money" if blanket < 0 else "pays off",
        delta_color="inverse" if blanket < 0 else "normal",
        help=f"All {len(y_true)} customers contacted: "
        f"{int(y_true.sum())} respond, {int((1 - y_true).sum())} do not.",
    )
    middle.metric(
        "Model targeting",
        money(targeted),
        delta=money(targeted - blanket) + " vs blanket",
        help="Only customers the model scores above 0.50 get contacted.",
    )
    right.metric(
        "Best threshold",
        money(optimal),
        delta=f"at cutoff {best['threshold']:.2f}",
        help="The profit-maximising cutoff found by sweeping every threshold.",
    )

    labels = ["Contact everyone", "Model @ 0.50", f"Model @ {best['threshold']:.2f}"]
    values = [blanket, targeted, optimal]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            marker_color=[STATUS["critical"] if v < 0 else PRIMARY for v in values],
            text=[money(v) for v in values],
            textposition="outside",
            textfont={"size": 13},
            hovertemplate="%{x}<br>Net profit: %{y:$,.0f}<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        **plotly_layout(
            title={
                "text": "Net campaign profit on the held-out test split",
                "font": {"size": 15},
                "x": 0,
            },
            height=250,
            yaxis={
                "gridcolor": "#e7e7e7",
                "linecolor": "#c2c2c2",
                "zerolinecolor": "#c2c2c2",
                "title": {"text": "Net profit (USD)", "font": {"size": 12, "color": "#666666"}},
                "tickfont": {"color": "#666666", "size": 12},
            },
        )
    )
    style_bars(fig)
    st.plotly_chart(fig, width="stretch")

    breakeven = cost / revenue
    st.caption(
        f"At ${cost:,.0f} per contact and ${revenue:,.0f} per response a customer "
        f"needs roughly a **{breakeven:.0%}** chance of converting to be worth "
        f"contacting. Raise the cost and the profit-optimal cutoff climbs with it — "
        f"it sits at **{best['threshold']:.2f}** right now."
    )


# --------------------------------------------------------------------------- #
# Model quality
# --------------------------------------------------------------------------- #
section("Model performance", icon="🎯")
st.caption(
    f"Selected model: **{metrics.get('selected_model', 'n/a')}**. "
    "Precision is the primary metric — a false positive is wasted contact cost — "
    "with recall as the secondary metric, since a missed responder is lost revenue."
)

cols = st.columns(5)
cols[0].metric("Precision", f"{test.get('precision', 0):.3f}")
cols[1].metric("Recall", f"{test.get('recall', 0):.3f}")
cols[2].metric("F1", f"{test.get('f1', 0):.3f}")
cols[3].metric("ROC AUC", f"{test.get('roc_auc', 0):.3f}")
cols[4].metric("Accuracy", f"{test.get('accuracy', 0):.3f}")

st.caption(
    f"Out of {test.get('tp', 0) + test.get('fp', 0)} customers the model flags, "
    f"{test.get('tp', 0)} actually respond and {test.get('fp', 0)} do not; "
    f"{test.get('fn', 0)} responders are missed."
)

comparison = load_comparison()
if not comparison.empty:
    with st.expander("All candidate models", expanded=False):
        st.dataframe(comparison, width="stretch", hide_index=True)
        st.caption(
            "Every model is trained on the same SMOTE-resampled training split "
            "and scored on the same untouched test split. The large train/test "
            "gap on the tree ensembles is expected: they fit the oversampled "
            "training data almost perfectly."
        )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
section("The data", icon="🗂️")
dataset = metadata.get("dataset", {})
cols = st.columns(4)
cols[0].metric("Customers", f"{dataset.get('rows', len(engineered)):,}")
cols[1].metric("Raw columns", dataset.get("columns", "—"))
cols[2].metric(
    "Response rate",
    f"{dataset.get('response_rate', 0) * 100:.2f}%",
)
cols[3].metric("Missing incomes", dataset.get("missing_income", "—"))

st.caption(
    f"Customers joined between {engineered['Dt_Customer'].min():%b %Y} and "
    f"{engineered['Dt_Customer'].max():%b %Y}. Age and tenure are anchored to "
    f"{metadata.get('reference_year', 2014)}, the collection year, so the engineered "
    "features do not drift each time the pipeline runs. The model uses "
    f"{len(metadata.get('features', []))} features, selected through ANOVA F-value, "
    "variance threshold, mutual information, tree importance, correlation and a VIF check."
)

with st.expander("The 17 model features", expanded=False):
    st.write(", ".join(f"`{f}`" for f in metadata.get("features", [])))
    st.caption(
        "Continuous features marked for the Yeo-Johnson power transform: "
        + ", ".join(f"`{f}`" for f in metadata.get("transform_features", []))
    )

section("Where to go next", icon="🧭")
st.markdown(
    """
| | Page | What it answers |
|---|---|---|
| 🔎 | **EDA** | Which traits separate responders from everyone else |
| 🧩 | **Segmentation** | How the base splits by RFM behaviour, and which segments respond |
| 🎯 | **Prediction** | Score one customer from a form, or a whole CSV at once |
| 💰 | **Simulation** | What threshold to ship, and the profit it implies |
| 🔬 | **Explainability** | Which features drive the model, globally and per customer |
"""
)
st.caption(
    "The three analysis notebooks and the written report live in the "
    "[GitHub repository](https://github.com/nurimammasri/Marketing-Campaign-Model-Prediction-by-Datalicious)."
)
