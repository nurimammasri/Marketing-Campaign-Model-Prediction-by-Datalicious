"""RFM segmentation: how the customer base splits, and who responds."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from components import (
    GRID,
    INK_MUTED,
    PRIMARY,
    SEQUENTIAL,
    configure_page,
    load_cluster_diagnostics,
    load_engineered,
    load_segments,
    missing_artifacts_notice,
    page_header,
    section,
    plotly_layout,
    sidebar_about,
    style_bars,
)
from src import config as cfg
from src import segmentation as seg

configure_page("Segmentation", "🧩")
sidebar_about()

page_header(
    "Customer Segmentation",
    "Recency, Frequency and Monetary behaviour, clustered into actionable segments.",
    icon="🧩",
)

if missing_artifacts_notice():
    st.stop()

df = load_engineered()
rfm = load_segments()

st.markdown(
    "No transaction log exists, so the RFM dimensions are read off the aggregate "
    "columns the retailer already keeps: **Recency** (days since last purchase), "
    "**Frequency** (purchases across all four channels) and **Monetary** (spend "
    "across all six categories). Each is clustered into five ordered bands, and the "
    "Recency + Frequency pair maps onto the standard RFM segment vocabulary."
)

profile = seg.segment_profile(df, rfm)
priority = rfm["Segment"].isin(seg.PRIORITY_SEGMENTS).sum()

cols = st.columns(4)
cols[0].metric("Segments found", rfm["Segment"].nunique())
cols[1].metric("Largest segment", profile.index[0])
cols[2].metric(
    "Priority customers",
    f"{priority:,}",
    help="Champions, Loyal customers, Potential loyalists and Need attention — "
    "the segments worth campaign budget.",
)
cols[3].metric(
    "Best responding segment",
    profile["Response Rate"].idxmax() if "Response Rate" in profile else "—",
)


# --------------------------------------------------------------------------- #
# Treemap — size is population, colour is response rate
# --------------------------------------------------------------------------- #
section("Segment map", icon="🗺️")
st.caption(
    "Tile size is the number of customers; colour is the share of that segment "
    "that actually responded to the last campaign. Every tile is labelled, so "
    "the colour only has to carry magnitude."
)

treemap_source = profile.reset_index()
fig = go.Figure(
    go.Treemap(
        labels=treemap_source["Segment"],
        parents=[""] * len(treemap_source),
        values=treemap_source["Customers"],
        marker={
            "colors": treemap_source["Response Rate"],
            "colorscale": [[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)],
            "line": {"width": 2, "color": "#ffffff"},
            "colorbar": {
                "title": {"text": "Response %", "font": {"size": 11, "color": INK_MUTED}},
                "tickfont": {"size": 11, "color": INK_MUTED},
                "outlinewidth": 0,
                "thickness": 14,
            },
        },
        # Treemap does not expose `marker.colors` as %{color} in templates, so
        # the response rate is carried through customdata instead.
        customdata=treemap_source[["Response Rate"]].to_numpy(),
        texttemplate=(
            "<b>%{label}</b><br>%{value:,.0f} customers"
            "<br>%{customdata[0]:.1f}% response"
        ),
        textfont={"size": 12},
        hovertemplate=(
            "<b>%{label}</b><br>%{value:,.0f} customers"
            "<br>Response rate: %{customdata[0]:.2f}%<extra></extra>"
        ),
    )
)
fig.update_layout(
    **plotly_layout(
        title={"text": "Customers by RFM segment", "font": {"size": 15}, "x": 0},
        height=330,
        margin={"l": 0, "r": 0, "t": 48, "b": 0},
    )
)
st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------- #
# Response rate by segment
# --------------------------------------------------------------------------- #
if "Response Rate" in profile.columns:
    section("Which segments respond", icon="📊")
    ordered = profile.sort_values("Response Rate", ascending=True)
    overall = df[cfg.TARGET].mean() * 100

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=ordered["Response Rate"],
            y=ordered.index,
            orientation="h",
            marker_color=PRIMARY,
            text=[f"{v:.1f}%" for v in ordered["Response Rate"]],
            textposition="outside",
            textfont={"size": 11},
            customdata=ordered["Customers"],
            hovertemplate=(
                "%{y}<br>Response rate: %{x:.2f}%"
                "<br>%{customdata:,.0f} customers<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.add_vline(
        x=overall,
        line_dash="dash",
        line_color=INK_MUTED,
        line_width=1.5,
        annotation_text=f"overall {overall:.1f}%",
        annotation_position="bottom right",
        annotation_font_color=INK_MUTED,
    )
    fig.update_layout(
        **plotly_layout(
            title={"text": "Response rate by segment", "font": {"size": 15}, "x": 0},
            height=330,
            margin={"l": 10, "r": 70, "t": 52, "b": 44},
            xaxis={
                "title": {"text": "Response rate (%)", "font": {"size": 12, "color": INK_MUTED}},
                "gridcolor": GRID,
                "linecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 12},
                "range": [0, ordered["Response Rate"].max() * 1.25],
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

section("Segment profile", icon="📋")
st.dataframe(profile, width="stretch")
st.caption(
    "`Avg Past Campaigns` counts how many of the five earlier campaigns that "
    "segment accepted on average — the strongest single signal in the model."
)


# --------------------------------------------------------------------------- #
# RFM scatter, coloured by the combined score
# --------------------------------------------------------------------------- #
section("The RFM space", icon="🔭")
st.caption(
    "Recency against spending, with dot size showing purchase frequency and "
    "colour showing the combined RFM score (0–12). The valuable customers sit "
    "to the left: recent, frequent and high-spending."
)

fig = go.Figure(
    go.Scattergl(
        x=rfm["Recency"],
        y=rfm["Monetary"],
        mode="markers",
        marker={
            "size": 8 + rfm["Frequency"] / rfm["Frequency"].max() * 12,
            "color": rfm["RFM_Score"],
            "colorscale": [[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)],
            "line": {"width": 1.5, "color": "#ffffff"},
            "colorbar": {
                "title": {"text": "RFM score", "font": {"size": 11, "color": INK_MUTED}},
                "tickfont": {"size": 11, "color": INK_MUTED},
                "outlinewidth": 0,
                "thickness": 14,
            },
            "opacity": 0.85,
        },
        customdata=rfm[["Frequency", "RFM_Score", "Segment"]],
        hovertemplate=(
            "Recency: %{x:.0f} days<br>Spending: %{y:$,.0f}"
            "<br>Purchases: %{customdata[0]:.0f}"
            "<br>RFM score: %{customdata[1]:.0f}"
            "<br>Segment: %{customdata[2]}<extra></extra>"
        ),
    )
)
fig.update_layout(
    **plotly_layout(
        title={"text": "Recency vs spending", "font": {"size": 15}, "x": 0},
        height=360,
        xaxis={
            "title": {"text": "Recency (days since last purchase)", "font": {"size": 12, "color": INK_MUTED}},
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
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
# How many clusters — two separate charts, never a dual axis
# --------------------------------------------------------------------------- #
section("Choosing the number of clusters", icon="📏")
st.caption(
    "Inertia and silhouette answer different questions on different scales, so "
    "they get a chart each rather than two y-axes on one."
)

diagnostics = load_cluster_diagnostics()
left, right = st.columns(2)

with left:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=diagnostics["k"],
            y=diagnostics["inertia"],
            mode="lines+markers",
            line={"color": PRIMARY, "width": 2},
            marker={"size": 9, "line": {"width": 2, "color": "#ffffff"}},
            hovertemplate="k = %{x}<br>Inertia: %{y:,.0f}<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        **plotly_layout(
            title={"text": "Elbow method (inertia)", "font": {"size": 15}, "x": 0},
            height=270,
            hovermode="x unified",
            xaxis={
                "title": {"text": "Number of clusters", "font": {"size": 12, "color": INK_MUTED}},
                "gridcolor": GRID,
                "linecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 12},
                "dtick": 1,
            },
            yaxis={
                "title": {"text": "Within-cluster inertia", "font": {"size": 12, "color": INK_MUTED}},
                "gridcolor": GRID,
                "linecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 12},
            },
        )
    )
    st.plotly_chart(fig, width="stretch")

with right:
    best_k = int(diagnostics.loc[diagnostics["silhouette"].idxmax(), "k"])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=diagnostics["k"],
            y=diagnostics["silhouette"],
            mode="lines+markers",
            line={"color": PRIMARY, "width": 2},
            marker={"size": 9, "line": {"width": 2, "color": "#ffffff"}},
            hovertemplate="k = %{x}<br>Silhouette: %{y:.3f}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_vline(
        x=best_k,
        line_dash="dash",
        line_color=INK_MUTED,
        line_width=1.5,
        annotation_text=f"best k = {best_k}",
        annotation_position="top",
        annotation_font_color=INK_MUTED,
    )
    fig.update_layout(
        **plotly_layout(
            title={"text": "Silhouette score", "font": {"size": 15}, "x": 0},
            height=270,
            hovermode="x unified",
            xaxis={
                "title": {"text": "Number of clusters", "font": {"size": 12, "color": INK_MUTED}},
                "gridcolor": GRID,
                "linecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 12},
                "dtick": 1,
            },
            yaxis={
                "title": {"text": "Mean silhouette", "font": {"size": 12, "color": INK_MUTED}},
                "gridcolor": GRID,
                "linecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 12},
            },
        )
    )
    st.plotly_chart(fig, width="stretch")

with st.expander("Cluster diagnostics table"):
    st.dataframe(
        diagnostics.round({"inertia": 1, "silhouette": 4}),
        width="stretch",
        hide_index=True,
    )

section("Cluster sizes", icon="🧩")
cluster_sizes = (
    rfm.groupby("KMeans_Cluster")
    .agg(
        Customers=("KMeans_Cluster", "size"),
        AvgRecency=("Recency", "mean"),
        AvgFrequency=("Frequency", "mean"),
        AvgMonetary=("Monetary", "mean"),
    )
    .round(1)
)
cluster_sizes.index = [f"Cluster {i}" for i in cluster_sizes.index]
st.dataframe(cluster_sizes, width="stretch")
st.caption(
    "A single K-Means run over all three scaled RFM dimensions at once, as a "
    "cross-check on the band-by-band segmentation above."
)
