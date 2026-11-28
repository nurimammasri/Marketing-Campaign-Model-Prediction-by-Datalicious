"""Campaign simulation: pick a threshold, see what it costs and earns."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from components import (
    GRID,
    INK,
    INK_MUTED,
    PRIMARY,
    SECONDARY,
    STATUS,
    configure_page,
    load_test_predictions,
    missing_artifacts_notice,
    money,
    page_header,
    section,
    plotly_layout,
    sidebar_about,
    style_bars,
    subhead,
)
from src import config as cfg
from src import modeling

configure_page("Simulation", "💰")
sidebar_about()

page_header(
    "Campaign Simulation",
    "What the model is worth at each decision threshold, in campaign money.",
    icon="💰",
)

if missing_artifacts_notice():
    st.stop()

predictions = load_test_predictions()
if predictions.empty:
    st.error(
        "`reports/test_predictions.csv` is missing. Run `python scripts/train.py` first."
    )
    st.stop()

y_true = predictions["y_true"].to_numpy()
y_proba = predictions["y_proba"].to_numpy()

st.markdown(
    f"Computed on the **{len(y_true)} held-out customers** the model never saw. "
    f"Economics come from the dataset's own constant columns — **${cfg.Z_COST_CONTACT}** "
    f"per contact, **${cfg.Z_REVENUE}** per response — and can be overridden below."
)

controls = st.columns(3)
threshold = controls[0].slider(
    "Decision threshold", 0.05, 0.95, 0.50, 0.01,
    help="Contact every customer whose predicted probability reaches this value.",
)
cost = controls[1].number_input(
    f"Cost per contact (USD)", 0.5, 50.0, float(cfg.Z_COST_CONTACT), 0.5
)
revenue = controls[2].number_input(
    "Revenue per response (USD)", 1.0, 500.0, float(cfg.Z_REVENUE), 1.0
)

# --------------------------------------------------------------------------- #
# Current threshold
# --------------------------------------------------------------------------- #
predicted = (y_proba >= threshold).astype(int)
tp = int(((predicted == 1) & (y_true == 1)).sum())
fp = int(((predicted == 1) & (y_true == 0)).sum())
fn = int(((predicted == 0) & (y_true == 1)).sum())
tn = int(((predicted == 0) & (y_true == 0)).sum())

econ = modeling.campaign_economics(tp, fp, cost=cost, revenue=revenue)
precision = tp / (tp + fp) if (tp + fp) else 0.0
recall = tp / (tp + fn) if (tp + fn) else 0.0

blanket = modeling.campaign_economics(
    tp=int(y_true.sum()), fp=int((1 - y_true).sum()), cost=cost, revenue=revenue
)

cols = st.columns(5)
cols[0].metric("Contacted", f"{econ['contacted']:,}")
cols[1].metric("Responders reached", f"{tp:,}", delta=f"{recall:.1%} of all responders")
cols[2].metric("Precision", f"{precision:.1%}")
cols[3].metric("Campaign cost", money(econ["cost"]))
cols[4].metric(
    "Net profit",
    money(econ["profit"]),
    delta=money(econ["profit"] - blanket["profit"]) + " vs blanket",
)

if econ["profit"] <= 0:
    st.warning(
        f"At a {threshold:.2f} threshold this campaign does not pay for itself. "
        "Raise the threshold to contact fewer, better-qualified customers."
    )


# --------------------------------------------------------------------------- #
# Confusion matrix
# --------------------------------------------------------------------------- #
left, right = st.columns([1, 1.25])

with left:
    subhead("Who gets contacted", "🎯")
    matrix = np.array([[tn, fp], [fn, tp]])
    heat = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Not contacted", "Contacted"],
            y=["Would not respond", "Would respond"],
            # One hue, light to dark: these cells encode magnitude only.
            colorscale=[
                [0.0, "#cce3fd"],
                [0.5, "#6aabf1"],
                [1.0, "#0e3d7e"],
            ],
            showscale=False,
            text=matrix,
            texttemplate="%{text:,}",
            textfont={"size": 22},
            hovertemplate="%{y} / %{x}<br>%{z:,} customers<extra></extra>",
            xgap=2,
            ygap=2,
        )
    )
    heat.update_layout(
        **plotly_layout(
            title={"text": f"Outcome at threshold {threshold:.2f}", "font": {"size": 15}, "x": 0},
            height=265,
            xaxis={"tickfont": {"color": INK_MUTED, "size": 12}, "gridcolor": "rgba(0,0,0,0)"},
            yaxis={"tickfont": {"color": INK_MUTED, "size": 12}, "gridcolor": "rgba(0,0,0,0)"},
        )
    )
    st.plotly_chart(heat, width="stretch")
    st.caption(
        f"**{fp}** customers contacted for nothing (wasted {money(fp * cost)}), "
        f"**{fn}** responders missed (forgone {money(fn * revenue)})."
    )

with right:
    subhead("Against the alternatives", "⚖️")
    random_hits = int(round(econ["contacted"] * y_true.mean()))
    random_econ = modeling.campaign_economics(
        tp=random_hits,
        fp=econ["contacted"] - random_hits,
        cost=cost,
        revenue=revenue,
    )
    strategies = {
        "Contact everyone": blanket["profit"],
        f"Random, same volume": random_econ["profit"],
        f"Model @ {threshold:.2f}": econ["profit"],
    }
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=list(strategies.keys()),
            y=list(strategies.values()),
            marker_color=[
                STATUS["critical"] if v < 0 else PRIMARY for v in strategies.values()
            ],
            text=[money(v) for v in strategies.values()],
            textposition="outside",
            textfont={"size": 13},
            hovertemplate="%{x}<br>Net profit: %{y:$,.0f}<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        **plotly_layout(
            title={"text": "Net profit by targeting strategy", "font": {"size": 15}, "x": 0},
            height=265,
            yaxis={
                "title": {"text": "Net profit (USD)", "font": {"size": 12, "color": INK_MUTED}},
                "gridcolor": GRID,
                "linecolor": "#c2c2c2",
                "zerolinecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 12},
            },
        )
    )
    style_bars(fig)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "The random baseline contacts the same number of customers as the model "
        "but picks them at the base response rate — it isolates how much of the "
        "gain comes from ranking rather than from simply contacting fewer people."
    )


# --------------------------------------------------------------------------- #
# Threshold sweep
# --------------------------------------------------------------------------- #
section("Every threshold at once", icon="🎛️")

curve = modeling.threshold_curve(y_true, y_proba, cost=cost, revenue=revenue)
best = curve.loc[curve["profit"].idxmax()]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=curve["threshold"],
        y=curve["profit"],
        mode="lines",
        line={"color": PRIMARY, "width": 2},
        hovertemplate="Threshold %{x:.2f}<br>Net profit: %{y:$,.0f}<extra></extra>",
        showlegend=False,
    )
)
fig.add_hline(y=0, line_color="#c2c2c2", line_width=1)
fig.add_vline(
    x=float(best["threshold"]),
    line_dash="dash",
    line_color=STATUS["good"],
    line_width=2,
    annotation_text=f"best {best['threshold']:.2f} · {money(best['profit'])}",
    annotation_position="top left",
    annotation_font_color=STATUS["good"],
)
fig.add_vline(
    x=threshold,
    line_dash="dot",
    line_color=INK_MUTED,
    line_width=2,
    annotation_text="current",
    annotation_position="bottom right",
    annotation_font_color=INK_MUTED,
)
fig.update_layout(
    **plotly_layout(
        title={"text": "Net campaign profit across thresholds", "font": {"size": 15}, "x": 0},
        height=300,
        hovermode="x unified",
        xaxis={
            "title": {"text": "Decision threshold", "font": {"size": 12, "color": INK_MUTED}},
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
        },
        yaxis={
            "title": {"text": "Net profit (USD)", "font": {"size": 12, "color": INK_MUTED}},
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "zerolinecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
        },
    )
)
st.plotly_chart(fig, width="stretch")

st.caption(
    f"Profit peaks at a **{best['threshold']:.2f}** threshold "
    f"({money(best['profit'])}), contacting {int(best['contacted'])} customers "
    f"and reaching {int(best['tp'])} of the {int(y_true.sum())} responders. "
    "The curve is flat near the peak, so anything in that region is a defensible "
    "choice — pick by how much volume the marketing team wants."
)

# Precision and recall get their own chart: they share a 0-1 scale with each
# other but not with profit, and a second y-axis would make the crossing point
# meaningless.
fig = go.Figure()
for label, column, color in (
    ("Precision", "precision", PRIMARY),
    ("Recall", "recall", SECONDARY),
):
    fig.add_trace(
        go.Scatter(
            name=label,
            x=curve["threshold"],
            y=curve[column],
            mode="lines",
            line={"color": color, "width": 2},
            hovertemplate=f"{label}: %{{y:.3f}}<extra></extra>",
        )
    )
fig.add_vline(
    x=threshold, line_dash="dot", line_color=INK_MUTED, line_width=2
)
fig.update_layout(
    **plotly_layout(
        title={"text": "Precision and recall across thresholds", "font": {"size": 15}, "x": 0},
        height=285,
        hovermode="x unified",
        xaxis={
            "title": {"text": "Decision threshold", "font": {"size": 12, "color": INK_MUTED}},
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
        },
        yaxis={
            "title": {"text": "Score", "font": {"size": 12, "color": INK_MUTED}},
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
            "range": [0, 1],
        },
    )
)
st.plotly_chart(fig, width="stretch")

with st.expander("Threshold sweep table"):
    display = curve[
        [
            "threshold",
            "precision",
            "recall",
            "f1",
            "tp",
            "fp",
            "fn",
            "contacted",
            "cost",
            "revenue",
            "profit",
            "roi",
        ]
    ].round(
        {
            "precision": 3,
            "recall": 3,
            "f1": 3,
            "cost": 0,
            "revenue": 0,
            "profit": 0,
            "roi": 3,
        }
    )
    st.dataframe(display, width="stretch", hide_index=True, height=320)
    st.download_button(
        "Download sweep (CSV)",
        data=curve.to_csv(index=False).encode("utf-8"),
        file_name="threshold_sweep.csv",
        mime="text/csv",
    )

section("Reading this page", icon="🧭")
st.markdown(
    f"""
Contacting the whole list loses **{money(abs(blanket['profit']))}**: 85% of contacts
go to customers who will not buy, and each still costs ${cost:,.0f}. The model does not
make the campaign cheaper by being clever about messaging — it makes it profitable by
**not sending most of it**. That is also why precision is the metric to optimise: a
contact needs roughly a **{cost / revenue:.0%}** conversion chance just to break even,
so a false positive is a direct loss while a false negative only forgoes upside.
"""
)
