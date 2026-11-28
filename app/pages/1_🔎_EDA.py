"""Exploratory analysis: what separates a responder from everyone else."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import (
    GRID,
    INK_MUTED,
    PRIMARY,
    RESPONSE_COLORS,
    SERIES,
    configure_page,
    load_engineered,
    missing_artifacts_notice,
    page_header,
    section,
    plotly_layout,
    sidebar_about,
    style_bars,
)
from src import config as cfg

configure_page("EDA", "🔎")
sidebar_about()

page_header(
    "Exploratory Data Analysis",
    "Response rate cut by demographics, spending and purchase behaviour.",
    icon="🔎",
)

if missing_artifacts_notice():
    st.stop()

df = load_engineered()

# --------------------------------------------------------------------------- #
# Filters — one row of controls, above the charts
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### Filters")
    age_groups = st.multiselect(
        "Age group",
        ["Young Adult", "Adult", "Senior Adult"],
        default=["Young Adult", "Adult", "Senior Adult"],
    )
    income_segments = st.multiselect(
        "Income segment",
        ["Low", "Medium", "High"],
        default=["Low", "Medium", "High"],
    )
    child_choice = st.radio(
        "Dependents", ["All", "Has children", "No children"], horizontal=False
    )

mask = df["Age_group"].isin(age_groups) & df["Income_sgmt"].isin(income_segments)
if child_choice == "Has children":
    mask &= df["Has_child"] == 1
elif child_choice == "No children":
    mask &= df["Has_child"] == 0

view = df[mask]

if view.empty:
    st.warning("No customers match the current filters.")
    st.stop()

overall_rate = view[cfg.TARGET].mean()

cols = st.columns(4)
cols[0].metric("Customers in view", f"{len(view):,}")
cols[1].metric("Responders", f"{int(view[cfg.TARGET].sum()):,}")
cols[2].metric("Response rate", f"{overall_rate * 100:.2f}%")
cols[3].metric("Avg spending", f"${view['Spending'].mean():,.0f}")


# --------------------------------------------------------------------------- #
# Response rate by category
# --------------------------------------------------------------------------- #
section("Response rate by customer trait", icon="📊")
st.caption(
    "Bars show the share of each group that responded. The dashed line is the "
    f"overall rate in the current view ({overall_rate * 100:.2f}%) — bars above it "
    "are the groups worth over-weighting in a campaign."
)

CATEGORY_ORDER = {
    "Education": ["Basic", "Graduation", "Master", "PhD"],
    "Marital_Status": ["Single", "Married", "Divorced"],
    "Age_group": ["Young Adult", "Adult", "Senior Adult"],
    "Income_sgmt": ["Low", "Medium", "High"],
    "Dependents": [0, 1, 2, 3],
    "Recency_sgmt": [0, 1, 2, 3, 4],
}

LABELS = {
    "Education": "Education",
    "Marital_Status": "Marital status",
    "Age_group": "Age group",
    "Income_sgmt": "Income segment",
    "Dependents": "Number of dependents",
    "Recency_sgmt": "Recency score (4 = most recent)",
}

chosen = st.selectbox(
    "Break down by",
    list(CATEGORY_ORDER.keys()),
    format_func=lambda key: LABELS[key],
)

grouped = (
    view.groupby(chosen)[cfg.TARGET]
    .agg(["mean", "count", "sum"])
    .reindex([c for c in CATEGORY_ORDER[chosen] if c in view[chosen].unique()])
    .dropna(subset=["mean"])
)
grouped["rate_pct"] = grouped["mean"] * 100

# A single hue: these bars encode magnitude, and identity already lives on the axis.
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=[str(i) for i in grouped.index],
        y=grouped["rate_pct"],
        marker_color=PRIMARY,
        text=[f"{v:.1f}%" for v in grouped["rate_pct"]],
        textposition="outside",
        customdata=np.stack([grouped["count"], grouped["sum"]], axis=-1),
        hovertemplate=(
            "%{x}<br>Response rate: %{y:.2f}%"
            "<br>%{customdata[1]:,.0f} of %{customdata[0]:,.0f} customers<extra></extra>"
        ),
        showlegend=False,
    )
)
fig.add_hline(
    y=overall_rate * 100,
    line_dash="dash",
    line_color=INK_MUTED,
    line_width=1.5,
    annotation_text=f"overall {overall_rate * 100:.1f}%",
    annotation_position="bottom left",
    annotation_font_color=INK_MUTED,
)
fig.update_layout(
    **plotly_layout(
        title={"text": f"Response rate by {LABELS[chosen].lower()}", "font": {"size": 15}, "x": 0},
        height=300,
        yaxis={
            "title": {"text": "Response rate (%)", "font": {"size": 12, "color": INK_MUTED}},
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
        },
    )
)
style_bars(fig)
st.plotly_chart(fig, width="stretch")

with st.expander("Table view"):
    table = grouped.rename(
        columns={
            "mean": "Response rate",
            "count": "Customers",
            "sum": "Responders",
        }
    )[["Customers", "Responders", "Response rate"]]
    table["Response rate"] = (table["Response rate"] * 100).round(2).astype(str) + "%"
    st.dataframe(table, width="stretch")


# --------------------------------------------------------------------------- #
# Spending and channels, responders vs the rest
# --------------------------------------------------------------------------- #
section("Spending and channels", icon="🛒")

left, right = st.columns(2)

PRODUCT_LABELS = {
    "MntWines": "Wines",
    "MntFruits": "Fruits",
    "MntMeatProducts": "Meat",
    "MntFishProducts": "Fish",
    "MntSweetProducts": "Sweets",
    "MntGoldProds": "Gold",
}

CHANNEL_LABELS = {
    "NumWebPurchases": "Web",
    "NumCatalogPurchases": "Catalog",
    "NumStorePurchases": "Store",
    "NumDealsPurchases": "Deals",
}


def grouped_mean_chart(columns: dict, title: str, yaxis_title: str) -> go.Figure:
    """Mean of each column for responders and non-responders, side by side."""
    figure = go.Figure()
    for label, flag in (("No Response", 0), ("Response", 1)):
        subset = view[view[cfg.TARGET] == flag]
        means = [subset[col].mean() for col in columns]
        figure.add_trace(
            go.Bar(
                name=label,
                x=list(columns.values()),
                y=means,
                marker_color=RESPONSE_COLORS[label],
                text=[f"{m:,.0f}" for m in means],
                textposition="outside",
                textfont={"size": 11},
                hovertemplate=f"{label}<br>%{{x}}: %{{y:,.1f}}<extra></extra>",
            )
        )
    figure.update_layout(
        **plotly_layout(
            title={"text": title, "font": {"size": 15}, "x": 0},
            height=310,
            barmode="group",
            yaxis={
                "title": {"text": yaxis_title, "font": {"size": 12, "color": INK_MUTED}},
                "gridcolor": GRID,
                "linecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 12},
            },
        )
    )
    return style_bars(figure)


with left:
    st.plotly_chart(
        grouped_mean_chart(
            PRODUCT_LABELS, "Average spend per product category", "Average spend (USD)"
        ),
        width="stretch",
    )

with right:
    st.plotly_chart(
        grouped_mean_chart(
            CHANNEL_LABELS, "Average purchases per channel", "Average purchases"
        ),
        width="stretch",
    )

st.caption(
    "Catalog purchases separate the two groups most sharply in relative terms, "
    "which is why `NumCatalogPurchases` survived feature selection while the "
    "store and web counts did not."
)


# --------------------------------------------------------------------------- #
# Income x spending scatter
# --------------------------------------------------------------------------- #
section("Income against spending", icon="💸")
st.caption(
    "Each dot is one customer. Responders cluster in the upper-right — higher "
    "income and higher basket — but they are not confined to it, which is what "
    "leaves room for a model to beat a simple income cutoff."
)

fig = go.Figure()
for label, flag in (("No Response", 0), ("Response", 1)):
    subset = view[view[cfg.TARGET] == flag]
    fig.add_trace(
        go.Scattergl(
            name=label,
            x=subset["Income"],
            y=subset["Spending"],
            mode="markers",
            marker={
                "size": 8,
                "color": RESPONSE_COLORS[label],
                "line": {"width": 2, "color": "#ffffff"},
                "opacity": 0.75 if flag == 0 else 0.95,
            },
            hovertemplate=(
                f"{label}<br>Income: %{{x:$,.0f}}<br>Spending: %{{y:$,.0f}}<extra></extra>"
            ),
        )
    )
fig.update_layout(
    **plotly_layout(
        title={"text": "Income vs total spending", "font": {"size": 15}, "x": 0},
        height=340,
        xaxis={
            "title": {"text": "Income (USD)", "font": {"size": 12, "color": INK_MUTED}},
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
            "range": [0, min(view["Income"].quantile(0.999) * 1.05, 200_000)],
        },
        yaxis={
            "title": {"text": "Total spending (USD)", "font": {"size": 12, "color": INK_MUTED}},
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
        },
    )
)
st.plotly_chart(fig, width="stretch")


# --------------------------------------------------------------------------- #
# Correlation
# --------------------------------------------------------------------------- #
section("What correlates with responding", icon="🔗")
st.caption(
    "Pearson correlation against `Response`, across the engineered features. "
    "Blue bars push a customer toward responding, red bars away from it."
)

numeric = view.select_dtypes(include=[np.number])
correlations = (
    numeric.corr(numeric_only=True)[cfg.TARGET]
    .drop(labels=[cfg.TARGET], errors="ignore")
    .dropna()
    .sort_values()
)
top = pd.concat([correlations.head(10), correlations.tail(10)])

fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=top.to_numpy(),
        y=top.index,
        orientation="h",
        # Diverging encoding: two hues for the two signs, nothing at the midpoint.
        marker_color=[SERIES[0] if v >= 0 else "#dc3c3d" for v in top.to_numpy()],
        text=[f"{v:+.2f}" for v in top.to_numpy()],
        textposition="outside",
        textfont={"size": 11},
        hovertemplate="%{y}<br>Correlation: %{x:+.3f}<extra></extra>",
        showlegend=False,
    )
)
fig.update_layout(
    **plotly_layout(
        title={"text": "Correlation with Response", "font": {"size": 15}, "x": 0},
        height=430,
        margin={"l": 10, "r": 60, "t": 52, "b": 44},
        xaxis={
            "title": {"text": "Pearson r", "font": {"size": 12, "color": INK_MUTED}},
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "zerolinecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
            "range": [min(top.min() * 1.35, -0.1), max(top.max() * 1.35, 0.1)],
        },
        yaxis={
            "gridcolor": "rgba(0,0,0,0)",
            "linecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
        },
    )
)
style_bars(fig)
st.plotly_chart(fig, width="stretch")

with st.expander("Full correlation table"):
    st.dataframe(
        correlations.sort_values(ascending=False)
        .round(4)
        .rename("Correlation with Response")
        .to_frame(),
        width="stretch",
    )
