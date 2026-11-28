"""Exploratory analysis: what separates a responder from everyone else."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import (
    SEQUENTIAL,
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
section(
    "Plot any two attributes against each other",
    "Each dot is one customer, coloured by whether they responded. Pick the axes "
    "yourself — the point of the default pairing is that responders lean "
    "upper-right without being confined to it, which is the room a model has over "
    "a simple income cutoff.",
    icon="💸",
)

SCATTER_AXES = {
    "Income (USD)": "Income",
    "Total spending (USD)": "Spending",
    "Age": "Age",
    "Days since last purchase": "Recency",
    "Tenure in months": "Lifetime",
    "Total purchases": "Total_Purchases",
    "Catalog purchases": "NumCatalogPurchases",
    "Web visits / month": "NumWebVisitsMonth",
    "Past campaigns accepted": "Total_Cmp",
}
SCATTER_AXES = {k: v for k, v in SCATTER_AXES.items() if v in view.columns}

axis_row = st.columns([1, 1, 1])
x_label = axis_row[0].selectbox("Horizontal axis", list(SCATTER_AXES), index=0)
y_label = axis_row[1].selectbox("Vertical axis", list(SCATTER_AXES), index=1)
add_medians = axis_row[2].checkbox(
    "Show the median of each group",
    value=True,
    help="Dashed crosshairs, one pair per response group, at the median of each axis.",
)
x_col, y_col = SCATTER_AXES[x_label], SCATTER_AXES[y_label]

fig = go.Figure()
for label, flag in (("No Response", 0), ("Response", 1)):
    subset = view[view[cfg.TARGET] == flag]
    fig.add_trace(
        go.Scattergl(
            name=label,
            x=subset[x_col],
            y=subset[y_col],
            mode="markers",
            marker={
                "size": 8,
                "color": RESPONSE_COLORS[label],
                "line": {"width": 2, "color": "#ffffff"},
                "opacity": 0.75 if flag == 0 else 0.95,
            },
            hovertemplate=(
                f"{label}<br>{x_label}: %{{x:,.0f}}"
                f"<br>{y_label}: %{{y:,.0f}}<extra></extra>"
            ),
        )
    )
    if add_medians and not subset.empty:
        fig.add_vline(
            x=float(subset[x_col].median()),
            line_dash="dash",
            line_width=1.5,
            line_color=RESPONSE_COLORS[label],
            opacity=0.55,
        )
        fig.add_hline(
            y=float(subset[y_col].median()),
            line_dash="dash",
            line_width=1.5,
            line_color=RESPONSE_COLORS[label],
            opacity=0.55,
        )

x_axis = {
    "title": {"text": x_label, "font": {"size": 12, "color": INK_MUTED}},
    "gridcolor": GRID,
    "linecolor": "#c2c2c2",
    "tickfont": {"color": INK_MUTED, "size": 12},
}
if x_col == "Income":
    x_axis["range"] = [0, min(view["Income"].quantile(0.999) * 1.05, 200_000)]

fig.update_layout(
    **plotly_layout(
        title={"text": f"{y_label} against {x_label}", "font": {"size": 15}, "x": 0},
        height=360,
        xaxis=x_axis,
        yaxis={
            "title": {"text": y_label, "font": {"size": 12, "color": INK_MUTED}},
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
        },
    )
)
st.plotly_chart(fig, width="stretch")

if view[cfg.TARGET].nunique() > 1:
    yes = view[view[cfg.TARGET] == 1]
    no = view[view[cfg.TARGET] == 0]
    st.caption(
        f"Median {x_label.lower()}: **{yes[x_col].median():,.0f}** for responders "
        f"against **{no[x_col].median():,.0f}** for everyone else. "
        f"Median {y_label.lower()}: **{yes[y_col].median():,.0f}** against "
        f"**{no[y_col].median():,.0f}**. Drag to zoom, double-click to reset."
    )


# --------------------------------------------------------------------------- #
# Cross-tab: response rate where two traits meet
# --------------------------------------------------------------------------- #
section(
    "Response rate where two traits meet",
    "A single trait can hide an interaction. This crosses any two of them and "
    "prints the response rate in each cell, with the cell size on hover.",
    icon="🔀",
)

CROSS_TRAITS = {
    "Education": "Education",
    "Marital status": "Marital_Status",
    "Age group": "Age_group",
    "Income segment": "Income_sgmt",
    "Has children": "Has_child",
    "Recency band": "Recency_sgmt",
}
CROSS_TRAITS = {k: v for k, v in CROSS_TRAITS.items() if v in view.columns}

cross_row = st.columns([1, 1, 1])
row_label = cross_row[0].selectbox("Rows", list(CROSS_TRAITS), index=0, key="cross_rows")
col_label = cross_row[1].selectbox(
    "Columns", list(CROSS_TRAITS), index=min(1, len(CROSS_TRAITS) - 1), key="cross_cols"
)
min_cell = cross_row[2].number_input(
    "Hide cells below N customers",
    0,
    200,
    15,
    5,
    help="Small cells produce wild response rates; this blanks them out.",
)

row_col, col_col = CROSS_TRAITS[row_label], CROSS_TRAITS[col_label]
if row_col == col_col:
    st.info("Pick two different traits to cross.")
else:
    counts = view.pivot_table(
        index=row_col, columns=col_col, values=cfg.TARGET, aggfunc="size"
    )
    rates = (
        view.pivot_table(
            index=row_col, columns=col_col, values=cfg.TARGET, aggfunc="mean"
        )
        * 100
    )
    masked = rates.where(counts >= min_cell)

    heat = go.Figure(
        go.Heatmap(
            z=masked.to_numpy(),
            x=[str(c) for c in masked.columns],
            y=[str(i) for i in masked.index],
            colorscale=[
                [i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)
            ],
            text=masked.to_numpy(),
            texttemplate="%{text:.1f}%",
            textfont={"size": 12},
            customdata=counts.to_numpy(),
            hovertemplate=(
                f"{row_label}: %{{y}}<br>{col_label}: %{{x}}"
                "<br>Response rate: %{z:.2f}%"
                "<br>%{customdata:,.0f} customers<extra></extra>"
            ),
            xgap=3,
            ygap=3,
            colorbar={
                "title": {"text": "Response %", "font": {"size": 11, "color": INK_MUTED}},
                "tickfont": {"size": 11, "color": INK_MUTED},
                "outlinewidth": 0,
                "thickness": 14,
            },
        )
    )
    heat.update_layout(
        **plotly_layout(
            title={
                "text": f"Response rate: {row_label} x {col_label}",
                "font": {"size": 15},
                "x": 0,
            },
            height=95 + 46 * max(len(masked.index), 2),
            xaxis={
                "title": {"text": col_label, "font": {"size": 12, "color": INK_MUTED}},
                "gridcolor": "rgba(0,0,0,0)",
                "linecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 12},
            },
            yaxis={
                "title": {"text": row_label, "font": {"size": 12, "color": INK_MUTED}},
                "gridcolor": "rgba(0,0,0,0)",
                "linecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 12},
            },
        )
    )
    st.plotly_chart(heat, width="stretch")
    st.caption(
        f"Blank cells hold fewer than {min_cell} customers. Every cell carries its "
        "own number, so the colour only has to rank them."
    )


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
