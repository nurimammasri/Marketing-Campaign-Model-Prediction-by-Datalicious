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
)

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
# --------------------------------------------------------------------------- #
blanket = metrics.get("profit_contact_everyone")
targeted = metrics.get("profit_at_default_threshold")
optimal = metrics.get("profit_at_optimal_threshold")

if blanket is not None and targeted is not None:
    section("What the targeting is worth", icon="💰")
    st.caption(
        "Measured on the 560 held-out customers the model never saw during training."
    )
    left, middle, right = st.columns(3)
    left.metric(
        "Contact everyone",
        money(blanket),
        delta="loses money",
        delta_color="inverse",
        help="All 560 customers contacted: 83 respond, 477 do not.",
    )
    middle.metric(
        "Model targeting",
        money(targeted),
        delta=money(targeted - blanket) + " vs blanket",
        help="Only customers the model scores above 0.50 get contacted.",
    )
    right.metric(
        "Best threshold",
        money(optimal) if optimal is not None else "—",
        delta=f"at cutoff {metrics.get('profit_optimal_threshold', 0):.2f}",
        help="The profit-maximising cutoff found by sweeping every threshold.",
    )

    fig = go.Figure()
    labels = ["Contact everyone", "Model @ 0.50", f"Model @ {metrics.get('profit_optimal_threshold', 0):.2f}"]
    values = [blanket, targeted, optimal]
    colors = [
        STATUS["critical"] if v < 0 else PRIMARY for v in values
    ]
    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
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
