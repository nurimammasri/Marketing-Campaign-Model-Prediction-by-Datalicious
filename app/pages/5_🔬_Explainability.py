"""SHAP explainability: what drives the model globally and per customer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import (
    GRID,
    INK_MUTED,
    PRIMARY,
    SEQUENTIAL,
    SERIES,
    STATUS,
    configure_page,
    load_metadata,
    load_model,
    missing_artifacts_notice,
    page_header,
    section,
    plotly_layout,
    sidebar_about,
    style_bars,
)
from src import config as cfg
from src import explain as explain_mod

configure_page("Explainability", "🔬")
sidebar_about()

page_header(
    "Model Explainability",
    "SHAP values: which features move a prediction, and in which direction.",
    icon="🔬",
)

if missing_artifacts_notice():
    st.stop()

payload = {}
if cfg.SHAP_PATH.exists():
    payload = explain_mod.load_shap()

if not payload:
    st.error(
        "`models/shap_test.npz` is missing. Run `python scripts/train.py` first."
    )
    st.stop()

metadata = load_metadata()

st.markdown(
    "A Random Forest's feature importances say *how much* a feature matters, never "
    "*which way* it pushes. SHAP gives every feature a signed contribution per "
    "prediction, so the two come apart: the first chart ranks features by influence, "
    f"the second shows the direction of that influence across all "
    f"**{payload['values'].shape[0]}** held-out customers."
)

importance = explain_mod.global_importance(payload)

# --------------------------------------------------------------------------- #
# Global importance
# --------------------------------------------------------------------------- #
section("What the model relies on", icon="🔬")

ranked = importance.sort_values("mean_abs_shap", ascending=True)
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=ranked["mean_abs_shap"],
        y=ranked["feature"],
        orientation="h",
        marker_color=PRIMARY,
        text=[f"{v:.4f}" for v in ranked["mean_abs_shap"]],
        textposition="outside",
        textfont={"size": 11},
        hovertemplate="%{y}<br>Mean |SHAP|: %{x:.4f}<extra></extra>",
        showlegend=False,
    )
)
fig.update_layout(
    **plotly_layout(
        title={"text": "Mean absolute SHAP value per feature", "font": {"size": 15}, "x": 0},
        height=430,
        margin={"l": 10, "r": 80, "t": 52, "b": 44},
        xaxis={
            "title": {"text": "Mean |SHAP value|", "font": {"size": 12, "color": INK_MUTED}},
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
            "range": [0, ranked["mean_abs_shap"].max() * 1.25],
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

top_three = ", ".join(f"`{f}`" for f in importance["feature"].head(3))
st.caption(f"The three strongest drivers are {top_three}.")

with st.expander("Importance table"):
    st.dataframe(
        importance.round(5), width="stretch", hide_index=True
    )


# --------------------------------------------------------------------------- #
# Beeswarm-style view: SHAP value against feature value
# --------------------------------------------------------------------------- #
section("Direction of each feature's effect", icon="↔️")
st.caption(
    "One dot per customer. Horizontal position is that feature's SHAP "
    "contribution for that customer; colour is the feature's own value, low to "
    "high. A feature where high values sit on the right increases the predicted "
    "response probability."
)

feature_names = payload["feature_names"]
values = payload["values"]
feature_values = payload["features"]

selected = st.multiselect(
    "Features to show",
    feature_names,
    default=list(importance["feature"].head(6)),
)

if selected:
    fig = go.Figure()
    rng = np.random.default_rng(0)
    for row, name in enumerate(reversed(selected)):
        index = feature_names.index(name)
        shap_column = values[:, index]
        raw_column = feature_values[:, index]
        spread = raw_column.max() - raw_column.min()
        normalised = (
            (raw_column - raw_column.min()) / spread if spread else np.zeros_like(raw_column)
        )
        fig.add_trace(
            go.Scattergl(
                x=shap_column,
                # A little vertical jitter so overlapping dots stay countable.
                y=row + rng.uniform(-0.22, 0.22, size=len(shap_column)),
                mode="markers",
                marker={
                    "size": 8,
                    "color": normalised,
                    "colorscale": [
                        [i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)
                    ],
                    "showscale": row == len(selected) - 1,
                    "colorbar": {
                        "title": {
                            "text": "Feature value",
                            "font": {"size": 11, "color": INK_MUTED},
                        },
                        "tickvals": [0, 1],
                        "ticktext": ["low", "high"],
                        "tickfont": {"size": 11, "color": INK_MUTED},
                        "outlinewidth": 0,
                        "thickness": 14,
                    },
                    "line": {"width": 1, "color": "#ffffff"},
                    "opacity": 0.8,
                },
                customdata=np.stack([raw_column], axis=-1),
                hovertemplate=(
                    f"<b>{name}</b><br>SHAP: %{{x:+.4f}}"
                    "<br>Feature value: %{customdata[0]:.3f}<extra></extra>"
                ),
                showlegend=False,
            )
        )

    fig.add_vline(x=0, line_color="#c2c2c2", line_width=1)
    fig.update_layout(
        **plotly_layout(
            title={"text": "SHAP value distribution by feature", "font": {"size": 15}, "x": 0},
            height=110 + 48 * len(selected),
            margin={"l": 10, "r": 10, "t": 52, "b": 44},
            xaxis={
                "title": {
                    "text": "SHAP value (push toward responding ->)",
                    "font": {"size": 12, "color": INK_MUTED},
                },
                "gridcolor": GRID,
                "linecolor": "#c2c2c2",
                "zerolinecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 12},
            },
            yaxis={
                "tickmode": "array",
                "tickvals": list(range(len(selected))),
                "ticktext": list(reversed(selected)),
                "gridcolor": "rgba(0,0,0,0)",
                "linecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 12},
            },
        )
    )
    st.plotly_chart(fig, width="stretch")


# --------------------------------------------------------------------------- #
# Single customer, carried over from the Prediction page
# --------------------------------------------------------------------------- #
section(
    "How one feature's effect changes with another",
    "A dependence plot: horizontal is the feature's own value, vertical is the "
    "SHAP contribution it produced for that customer, and colour is a second "
    "feature. A sloped band means the model learned a monotone effect; a band "
    "that splits by colour means the two features interact.",
    icon="🧪",
)

dep_row = st.columns([1, 1, 1])
dep_feature = dep_row[0].selectbox(
    "Feature",
    feature_names,
    index=feature_names.index(importance["feature"].iloc[0]),
    key="dep_feature",
)
dep_colour = dep_row[1].selectbox(
    "Colour by", ["(none)"] + [f for f in feature_names if f != dep_feature],
    index=0, key="dep_colour",
)
dep_trend = dep_row[2].checkbox("Mark the zero line", value=True, key="dep_zero")

dep_index = feature_names.index(dep_feature)
dep_x = payload["features"][:, dep_index]
dep_y = payload["values"][:, dep_index]

marker = {
    "size": 7,
    "line": {"width": 1, "color": "#ffffff"},
    "opacity": 0.85,
}
if dep_colour == "(none)":
    marker["color"] = PRIMARY
    dep_custom = None
else:
    colour_index = feature_names.index(dep_colour)
    marker["color"] = payload["features"][:, colour_index]
    marker["colorscale"] = [
        [i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)
    ]
    marker["colorbar"] = {
        "title": {"text": dep_colour, "font": {"size": 11, "color": INK_MUTED}},
        "tickfont": {"size": 11, "color": INK_MUTED},
        "outlinewidth": 0,
        "thickness": 14,
    }
    dep_custom = payload["features"][:, colour_index]

dep = go.Figure()
dep.add_trace(
    go.Scattergl(
        x=dep_x,
        y=dep_y,
        mode="markers",
        marker=marker,
        customdata=dep_custom,
        hovertemplate=(
            f"{dep_feature}: %{{x:.3f}}"
            "<br>SHAP: %{y:+.4f}"
            + ("" if dep_custom is None else f"<br>{dep_colour}: %{{customdata:.3f}}")
            + "<extra></extra>"
        ),
        showlegend=False,
    )
)
if dep_trend:
    dep.add_hline(y=0, line_color="#c2c2c2", line_width=1.5)
dep.update_layout(
    **plotly_layout(
        title={
            "text": f"SHAP contribution of {dep_feature}",
            "font": {"size": 15},
            "x": 0,
        },
        height=330,
        xaxis={
            "title": {
                "text": f"{dep_feature} (transformed scale)",
                "font": {"size": 12, "color": INK_MUTED},
            },
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
        },
        yaxis={
            "title": {
                "text": "SHAP value",
                "font": {"size": 12, "color": INK_MUTED},
            },
            "gridcolor": GRID,
            "linecolor": "#c2c2c2",
            "zerolinecolor": "#c2c2c2",
            "tickfont": {"color": INK_MUTED, "size": 12},
        },
    )
)
st.plotly_chart(dep, width="stretch")
st.caption(
    "Features sit on the transformed scale the model sees, so read the shape of "
    "the relationship rather than the raw numbers on the horizontal axis."
)


section("A single prediction, broken down", icon="💧")

last = st.session_state.get("last_prediction")
if not last:
    st.info(
        "Score a customer on the **Prediction** page and the waterfall for that "
        "prediction will appear here."
    )
else:
    model = load_model()
    detail = explain_mod.explain_row(model, last["features"])
    base = detail["base_value"]
    contributions = pd.DataFrame(
        {
            "feature": detail["feature_names"],
            "shap": detail["values"],
            "value": detail["feature_values"],
        }
    ).sort_values("shap", key=lambda s: s.abs(), ascending=False)

    st.caption(
        f"Predicted probability **{last['probability']:.1%}**, starting from a "
        f"base rate of **{base:.1%}** and moved by each feature in turn."
    )

    waterfall = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["absolute"] + ["relative"] * len(contributions) + ["total"],
            x=["Base rate"] + contributions["feature"].tolist() + ["Prediction"],
            y=[base] + contributions["shap"].tolist() + [0],
            connector={"line": {"color": "#c2c2c2", "width": 1}},
            increasing={"marker": {"color": SERIES[0]}},
            decreasing={"marker": {"color": STATUS["critical"]}},
            totals={"marker": {"color": INK_MUTED}},
            textposition="outside",
            texttemplate="%{delta:+.3f}",
            textfont={"size": 10},
            hovertemplate="%{x}<br>Contribution: %{delta:+.4f}<extra></extra>",
        )
    )
    waterfall.update_layout(
        **plotly_layout(
            title={
                "text": "From base rate to prediction",
                "font": {"size": 15},
                "x": 0,
            },
            height=380,
            margin={"l": 10, "r": 10, "t": 48, "b": 110},
            xaxis={
                "tickangle": -45,
                "gridcolor": "rgba(0,0,0,0)",
                "linecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 11},
            },
            yaxis={
                "title": {
                    "text": "Response probability",
                    "font": {"size": 12, "color": INK_MUTED},
                },
                "gridcolor": GRID,
                "linecolor": "#c2c2c2",
                "tickfont": {"color": INK_MUTED, "size": 12},
            },
        )
    )
    st.plotly_chart(waterfall, width="stretch")

    with st.expander("Contribution table"):
        st.dataframe(
            contributions.round(4), width="stretch", hide_index=True
        )

st.markdown(
    """
#### Caveats worth stating

- SHAP values here are measured on the **transformed** feature scale, because
  that is what the model consumes. Read the sign and the ranking; the raw
  magnitudes are not in dollars or days.
- These are **associations the model learned**, not causal effects. A high
  `Total_Cmp` predicts a response because past acceptance predicts future
  acceptance — it does not mean sending more campaigns causes acceptance.
- The values are computed over the held-out test split only, so they describe
  the model's behaviour on data it was not fitted to.
"""
)
