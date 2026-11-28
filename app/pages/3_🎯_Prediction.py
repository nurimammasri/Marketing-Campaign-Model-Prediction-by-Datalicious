"""Score a single customer from a form, or a whole file at once.

The result block deliberately lives OUTSIDE the `if submitted:` branch and
reads from `st.session_state`. Streamlit reruns the whole script on every
widget change, so anything rendered inside the submit branch would vanish the
moment the reader touched a control — which is exactly what the what-if
sweep, the peer comparison and the SHAP depth control are for.
"""

from __future__ import annotations

import io
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import (
    GRID,
    INK,
    INK_MUTED,
    PRIMARY,
    SERIES,
    STATUS,
    configure_page,
    load_metadata,
    load_model,
    load_preprocessor,
    load_test_predictions,
    missing_artifacts_notice,
    money,
    page_header,
    plotly_layout,
    section,
    sidebar_about,
    style_bars,
    subhead,
)
from src import config as cfg

configure_page("Prediction", "🎯")
sidebar_about()

page_header(
    "Response Prediction",
    "Probability that a customer accepts the next campaign offer.",
    icon="🎯",
)

if missing_artifacts_notice():
    st.stop()

model = load_model()
preprocessor = load_preprocessor()
metadata = load_metadata()

threshold = st.slider(
    "Decision threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.01,
    help="A customer is targeted when their predicted probability reaches this "
    "value. The Simulation page shows what each threshold costs and earns.",
)

single_tab, batch_tab = st.tabs(["Single customer", "Batch scoring"])


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #
def score_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Raw customer rows -> (engineered feature matrix, response probability)."""
    features = preprocessor.transform(raw)
    return features, model.predict_proba(features)[:, 1]


# The what-if sweep refits nothing; it just re-scores one row ~28 times. Cached
# on the customer payload so dragging an unrelated control is free.
@st.cache_data(show_spinner=False)
def whatif_curve(payload: dict, column: str, grid: tuple[float, ...]) -> pd.DataFrame:
    rows = []
    for value in grid:
        variant = dict(payload)
        variant[column] = value
        frame = pd.DataFrame([variant])
        frame["Dt_Customer"] = pd.to_datetime(frame["Dt_Customer"])
        rows.append(frame)
    batch = pd.concat(rows, ignore_index=True)
    _, probabilities = score_frame(batch)
    return pd.DataFrame({"value": list(grid), "probability": probabilities})


@st.cache_data(show_spinner=False)
def flip_threshold(probability: float) -> float:
    """Smallest cutoff (to 2dp) at which this customer still gets contacted."""
    return float(np.floor(probability * 100) / 100)


# What the reader is allowed to move, and over what range. Each entry is a raw
# input column, so the sweep goes through the same feature pipeline as a form
# submission rather than poking the transformed matrix.
LEVERS: dict[str, tuple[str, tuple[float, ...], str]] = {
    "Days since last purchase": (
        "Recency",
        tuple(range(0, 100, 4)),
        "Lower recency means a more recently active customer.",
    ),
    "Yearly income (USD)": (
        "Income",
        tuple(range(5_000, 105_000, 4_000)),
        "Income is one of the strongest single predictors in the model.",
    ),
    "Catalog purchases": (
        "NumCatalogPurchases",
        tuple(range(0, 29)),
        "Catalog buying separates responders more sharply than store or web.",
    ),
    "Gold product spending (USD)": (
        "MntGoldProds",
        tuple(range(0, 330, 12)),
        "Gold spending survived feature selection where most categories did not.",
    ),
    "Web visits per month": (
        "NumWebVisitsMonth",
        tuple(range(0, 21)),
        "Visits without purchases tend to push the score down, not up.",
    ),
    "Deal purchases": (
        "NumDealsPurchases",
        tuple(range(0, 16)),
        "Heavy deal usage is a discount-seeking signal.",
    ),
}


# --------------------------------------------------------------------------- #
# Single customer — input form
# --------------------------------------------------------------------------- #
with single_tab:
    st.caption(
        "Enter raw customer attributes — age, tenure, spending and campaign "
        "history. The 17 model features are derived from these by the same code "
        "that produced the training set."
    )

    with st.form("single_customer"):
        subhead("Demographics", "👤")
        grid = st.columns(4)
        year_birth = grid[0].number_input("Year of birth", 1930, 2000, 1970, 1)
        education = grid[1].selectbox(
            "Education", ["Basic", "Graduation", "Master", "PhD"], index=1
        )
        marital = grid[2].selectbox(
            "Marital status", ["Divorced", "Married", "Single"], index=1
        )
        income = grid[3].number_input("Yearly income (USD)", 0, 200_000, 52_000, 1_000)

        grid = st.columns(4)
        kidhome = grid[0].number_input("Children at home", 0, 5, 0, 1)
        teenhome = grid[1].number_input("Teenagers at home", 0, 5, 0, 1)
        dt_customer = grid[2].date_input(
            "Customer since",
            value=date(2013, 1, 15),
            min_value=date(2012, 1, 1),
            max_value=date(2014, 12, 31),
            help="Tenure is measured against 2014, the year the data was collected.",
        )
        recency = grid[3].number_input("Days since last purchase", 0, 120, 30, 1)

        subhead("Spending over the last two years (USD)", "🛒")
        grid = st.columns(6)
        mnt_wines = grid[0].number_input("Wines", 0, 2_000, 300, 10)
        mnt_fruits = grid[1].number_input("Fruits", 0, 500, 25, 5)
        mnt_meat = grid[2].number_input("Meat", 0, 2_000, 160, 10)
        mnt_fish = grid[3].number_input("Fish", 0, 500, 35, 5)
        mnt_sweet = grid[4].number_input("Sweets", 0, 500, 27, 5)
        mnt_gold = grid[5].number_input("Gold", 0, 500, 44, 5)

        subhead("Purchases by channel", "📦")
        grid = st.columns(5)
        num_deals = grid[0].number_input("Deal purchases", 0, 20, 2, 1)
        num_web = grid[1].number_input("Web purchases", 0, 30, 4, 1)
        num_catalog = grid[2].number_input("Catalog purchases", 0, 30, 2, 1)
        num_store = grid[3].number_input("Store purchases", 0, 30, 5, 1)
        num_visits = grid[4].number_input("Web visits / month", 0, 25, 5, 1)

        subhead("Campaign history", "📯")
        row = st.columns(6)
        cmp1 = row[0].checkbox("Accepted campaign 1")
        cmp2 = row[1].checkbox("Accepted campaign 2")
        cmp3 = row[2].checkbox("Accepted campaign 3")
        cmp4 = row[3].checkbox("Accepted campaign 4")
        cmp5 = row[4].checkbox("Accepted campaign 5")
        complain = row[5].checkbox("Complained in last 2 years")

        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        payload = {
            "Year_Birth": year_birth,
            "Education": education,
            "Marital_Status": marital,
            "Income": float(income),
            "Kidhome": kidhome,
            "Teenhome": teenhome,
            "Dt_Customer": pd.Timestamp(dt_customer),
            "Recency": recency,
            "MntWines": mnt_wines,
            "MntFruits": mnt_fruits,
            "MntMeatProducts": mnt_meat,
            "MntFishProducts": mnt_fish,
            "MntSweetProducts": mnt_sweet,
            "MntGoldProds": mnt_gold,
            "NumDealsPurchases": num_deals,
            "NumWebPurchases": num_web,
            "NumCatalogPurchases": num_catalog,
            "NumStorePurchases": num_store,
            "NumWebVisitsMonth": num_visits,
            "AcceptedCmp1": int(cmp1),
            "AcceptedCmp2": int(cmp2),
            "AcceptedCmp3": int(cmp3),
            "AcceptedCmp4": int(cmp4),
            "AcceptedCmp5": int(cmp5),
            "Complain": int(complain),
        }
        features, probabilities = score_frame(pd.DataFrame([payload]))
        st.session_state["prediction"] = {
            "payload": payload,
            "features": features,
            "probability": float(probabilities[0]),
        }
        # Kept for the Explainability page, which reads the latest scored row.
        st.session_state["last_prediction"] = st.session_state["prediction"]

    # ----------------------------------------------------------------------- #
    # Result — rendered from session state, so every control below stays live
    # ----------------------------------------------------------------------- #
    state = st.session_state.get("prediction")
    if state is None:
        st.info(
            "Fill the form and press **Predict**. The result stays on screen "
            "afterwards, so you can move the threshold and the what-if controls "
            "without re-submitting."
        )
    else:
        payload = state["payload"]
        features = state["features"]
        probability = state["probability"]
        targeted = probability >= threshold
        expected = probability * cfg.Z_REVENUE - cfg.Z_COST_CONTACT
        breakeven = cfg.Z_COST_CONTACT / cfg.Z_REVENUE

        test = load_test_predictions()
        percentile = (
            float((test["y_proba"] < probability).mean() * 100)
            if not test.empty
            else float("nan")
        )

        st.markdown(
            f"""
            <div class="verdict {'go' if targeted else 'stop'}">
              <div class="lab">{'Contact this customer' if targeted else 'Skip this customer'}</div>
              <div class="big">{probability:.1%}</div>
              <p class="sub">Predicted probability of accepting the next offer
              — {'at or above' if targeted else 'below'} the {threshold:.0%} cutoff.</p>
              <div class="row">
                <div>Expected value<b>{money(expected)}</b></div>
                <div>Break-even at<b>{breakeven:.0%}</b></div>
                <div>Contacted up to a cutoff of<b>{flip_threshold(probability):.2f}</b></div>
                <div>Ranks above<b>{percentile:.0f}% of held-out customers</b></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        left, right = st.columns([1, 1.25])

        # -- gauge with graded bands ---------------------------------------- #
        with left:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=probability * 100,
                    number={"suffix": "%", "font": {"size": 38, "color": INK}},
                    delta={
                        "reference": threshold * 100,
                        "suffix": " pts vs cutoff",
                        "font": {"size": 12},
                        "increasing": {"color": STATUS["good"]},
                        "decreasing": {"color": STATUS["critical"]},
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "tickwidth": 1,
                            "tickcolor": INK_MUTED,
                            "tickfont": {"size": 10, "color": INK_MUTED},
                        },
                        "bar": {"color": PRIMARY, "thickness": 0.68},
                        "bgcolor": "rgba(0,0,0,0)",
                        "borderwidth": 0,
                        # Bands mark the economics, not arbitrary pretty colours:
                        # below break-even a contact loses money on average.
                        "steps": [
                            {"range": [0, breakeven * 100], "color": "#f3f4f6"},
                            {"range": [breakeven * 100, 60], "color": "#e3eefc"},
                            {"range": [60, 100], "color": "#cfe3fa"},
                        ],
                        "threshold": {
                            "line": {"color": STATUS["critical"], "width": 3},
                            "thickness": 0.85,
                            "value": threshold * 100,
                        },
                    },
                )
            )
            gauge.update_layout(
                **plotly_layout(
                    title={
                        "text": "Predicted response probability",
                        "font": {"size": 15},
                        "x": 0,
                    },
                    height=255,
                )
            )
            st.plotly_chart(gauge, width="stretch")
            st.caption(
                f"Red marker is the current cutoff ({threshold:.0%}). The pale "
                f"band below {breakeven:.0%} is where a contact loses money on average."
            )

        # -- where this customer sits among the held-out population --------- #
        with right:
            if test.empty:
                st.info("Run `python scripts/train.py` to enable the peer comparison.")
            else:
                hist = go.Figure()
                hist.add_trace(
                    go.Histogram(
                        x=test["y_proba"],
                        nbinsx=44,
                        marker_color="#cfe0f5",
                        marker_line_color="#ffffff",
                        marker_line_width=1.5,
                        hovertemplate="Probability %{x:.2f}<br>%{y} customers<extra></extra>",
                        showlegend=False,
                    )
                )
                hist.add_vline(
                    x=threshold,
                    line_dash="dash",
                    line_color=INK_MUTED,
                    line_width=1.5,
                    annotation_text="cutoff",
                    annotation_position="top left",
                    annotation_font_color=INK_MUTED,
                )
                hist.add_vline(
                    x=probability,
                    line_color=STATUS["critical"],
                    line_width=3,
                    annotation_text="this customer",
                    annotation_position="top right",
                    annotation_font_color=STATUS["critical"],
                )
                hist.update_layout(
                    **plotly_layout(
                        title={
                            "text": "Where this score sits among 560 held-out customers",
                            "font": {"size": 15},
                            "x": 0,
                        },
                        height=255,
                        bargap=0.04,
                        xaxis={
                            "title": {
                                "text": "Predicted probability",
                                "font": {"size": 12, "color": INK_MUTED},
                            },
                            "gridcolor": GRID,
                            "linecolor": "#c2c2c2",
                            "tickfont": {"color": INK_MUTED, "size": 11},
                            "range": [0, 1],
                        },
                        yaxis={
                            "title": {
                                "text": "Customers",
                                "font": {"size": 12, "color": INK_MUTED},
                            },
                            "gridcolor": GRID,
                            "linecolor": "#c2c2c2",
                            "tickfont": {"color": INK_MUTED, "size": 11},
                        },
                    )
                )
                st.plotly_chart(hist, width="stretch")
                st.caption(
                    f"Most customers score low — that is the 14.91% base rate "
                    f"showing up. This one is higher than {percentile:.0f}% of them."
                )

        # -- what-if sweep --------------------------------------------------- #
        section(
            "Move one attribute and watch the score",
            "Everything else stays exactly as submitted. The curve re-scores the "
            "same customer across the range, so it shows what the model does with "
            "that attribute for this profile — not a global rule.",
            icon="🎚️",
        )

        controls = st.columns([1.4, 1])
        lever_label = controls[0].selectbox(
            "Attribute to sweep", list(LEVERS), index=0, key="lever"
        )
        column, value_grid, lever_note = LEVERS[lever_label]
        show_breakeven = controls[1].checkbox(
            "Mark the break-even probability", value=True
        )

        curve = whatif_curve(payload, column, value_grid)
        current_value = float(payload[column])
        current_mark = float(
            np.interp(current_value, curve["value"], curve["probability"])
        )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=curve["value"],
                y=curve["probability"],
                mode="lines",
                line={"color": PRIMARY, "width": 3, "shape": "spline"},
                fill="tozeroy",
                fillcolor="rgba(37,125,224,.10)",
                hovertemplate=f"{lever_label}: %{{x:,.0f}}"
                "<br>Probability: %{y:.1%}<extra></extra>",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[current_value],
                y=[current_mark],
                mode="markers+text",
                marker={
                    "size": 15,
                    "color": STATUS["critical"],
                    "line": {"width": 3, "color": "#ffffff"},
                },
                text=[f"now {current_mark:.1%}"],
                textposition="top center",
                textfont={"size": 12, "color": STATUS["critical"]},
                hovertemplate="Submitted value: %{x:,.0f}"
                "<br>Probability: %{y:.1%}<extra></extra>",
                showlegend=False,
            )
        )
        fig.add_hline(
            y=threshold,
            line_dash="dash",
            line_color=INK_MUTED,
            line_width=1.5,
            annotation_text=f"cutoff {threshold:.2f}",
            annotation_position="top left",
            annotation_font_color=INK_MUTED,
        )
        if show_breakeven:
            fig.add_hline(
                y=breakeven,
                line_dash="dot",
                line_color=STATUS["good"],
                line_width=1.5,
                annotation_text=f"break-even {breakeven:.0%}",
                annotation_position="bottom left",
                annotation_font_color=STATUS["good"],
            )
        fig.update_layout(
            **plotly_layout(
                title={
                    "text": f"Predicted probability across {lever_label.lower()}",
                    "font": {"size": 15},
                    "x": 0,
                },
                height=300,
                hovermode="x unified",
                xaxis={
                    "title": {
                        "text": lever_label,
                        "font": {"size": 12, "color": INK_MUTED},
                    },
                    "gridcolor": GRID,
                    "linecolor": "#c2c2c2",
                    "tickfont": {"color": INK_MUTED, "size": 12},
                },
                yaxis={
                    "title": {
                        "text": "Response probability",
                        "font": {"size": 12, "color": INK_MUTED},
                    },
                    "gridcolor": GRID,
                    "linecolor": "#c2c2c2",
                    "tickfont": {"color": INK_MUTED, "size": 12},
                    "tickformat": ".0%",
                    "rangemode": "tozero",
                },
            )
        )
        st.plotly_chart(fig, width="stretch")

        swing = float(curve["probability"].max() - curve["probability"].min())
        crosses = curve.loc[curve["probability"] >= threshold, "value"]
        if crosses.empty:
            crossing_note = (
                f"this attribute alone never lifts the customer over the "
                f"{threshold:.0%} cutoff"
            )
        else:
            crossing_note = (
                f"the customer crosses the {threshold:.0%} cutoff between "
                f"**{crosses.min():,.0f}** and **{crosses.max():,.0f}**"
            )
        st.caption(f"{lever_note} Across this range the score moves {swing:.1%}, and {crossing_note}.")

        # -- SHAP for this single row ---------------------------------------- #
        section(
            "Why this score",
            "SHAP splits the prediction into one signed contribution per feature. "
            "Blue pushes toward responding, red away from it.",
            icon="🔬",
        )
        depth = st.slider(
            "Features to show", 5, len(cfg.FEATURES), 10, 1, key="shap_depth"
        )
        try:
            from src import explain as explain_mod

            detail = explain_mod.explain_row(model, features)
            contributions = (
                pd.DataFrame(
                    {
                        "feature": detail["feature_names"],
                        "shap": detail["values"],
                        "value": detail["feature_values"],
                    }
                )
                .assign(magnitude=lambda d: d["shap"].abs())
                .sort_values("magnitude", ascending=True)
                .tail(depth)
            )

            span = float(contributions["shap"].abs().max()) * 1.35 or 0.1

            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    x=contributions["shap"],
                    y=contributions["feature"],
                    orientation="h",
                    marker_color=[
                        SERIES[0] if v >= 0 else STATUS["critical"]
                        for v in contributions["shap"]
                    ],
                    text=[f"{v:+.3f}" for v in contributions["shap"]],
                    textposition="outside",
                    textfont={"size": 11},
                    customdata=contributions["value"],
                    hovertemplate="%{y}<br>SHAP: %{x:+.4f}"
                    "<br>Feature value (transformed): %{customdata:.3f}<extra></extra>",
                    showlegend=False,
                )
            )
            fig.update_layout(
                **plotly_layout(
                    title={
                        "text": "Feature contributions to this prediction",
                        "font": {"size": 15},
                        "x": 0,
                    },
                    height=120 + 27 * depth,
                    margin={"l": 10, "r": 30, "t": 52, "b": 44},
                    xaxis={
                        "title": {
                            "text": "SHAP value (push toward responding ->)",
                            "font": {"size": 12, "color": INK_MUTED},
                        },
                        "gridcolor": GRID,
                        "linecolor": "#c2c2c2",
                        "zerolinecolor": "#c2c2c2",
                        "tickfont": {"color": INK_MUTED, "size": 12},
                        "range": [-span, span],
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
            st.caption(
                "Values sit on the transformed feature scale, so read the "
                "direction and the ranking rather than the raw magnitude."
            )
        except Exception as error:  # pragma: no cover - diagnostic path
            st.warning(f"SHAP explanation unavailable: {error}")

        with st.expander("Engineered feature values sent to the model"):
            st.dataframe(features.T.rename(columns={0: "value"}), width="stretch")


# --------------------------------------------------------------------------- #
# Batch scoring
# --------------------------------------------------------------------------- #
with batch_tab:
    st.caption(
        "Upload a customer file with the same raw columns as the source dataset. "
        "Semicolon- and comma-separated files are both accepted."
    )

    required = cfg.RAW_INPUT_FEATURES
    with st.expander("Required columns"):
        st.write(", ".join(f"`{c}`" for c in required))
        st.caption(
            "`ID` and `Response` are optional: if present, `ID` is carried "
            "through to the output and `Response` is used to report accuracy."
        )

    uploaded = st.file_uploader("Customer file", type=["csv"])
    use_sample = st.checkbox(
        f"Score the bundled dataset instead ({cfg.RAW_DATA_PATH.name}, 2,240 customers)"
    )

    frame = None
    if use_sample:
        from src import data as data_mod

        frame = data_mod.load_raw()
    elif uploaded is not None:
        content = uploaded.getvalue()
        for sep in (";", ","):
            try:
                candidate = pd.read_csv(io.BytesIO(content), sep=sep)
            except Exception:
                continue
            if candidate.shape[1] > 1:
                frame = candidate
                break
        if frame is None:
            st.error("Could not parse that file as CSV.")

    if frame is not None:
        missing = [c for c in required if c not in frame.columns]
        if missing:
            st.error(
                "The file is missing required columns: "
                + ", ".join(f"`{c}`" for c in missing)
            )
        else:
            from src import data as data_mod

            cleaned = data_mod.clean(frame)
            features, probabilities = score_frame(cleaned)

            output = pd.DataFrame()
            if cfg.ID_COL in frame.columns:
                output[cfg.ID_COL] = frame[cfg.ID_COL].to_numpy()
            output["response_probability"] = probabilities.round(4)
            output["targeted"] = (probabilities >= threshold).astype(int)
            output["expected_value"] = (
                probabilities * cfg.Z_REVENUE - cfg.Z_COST_CONTACT
            ).round(2)
            output["spending"] = (
                cleaned[cfg.PRODUCT_COLS].sum(axis=1).to_numpy()
                if all(c in cleaned.columns for c in cfg.PRODUCT_COLS)
                else np.nan
            )
            output["income"] = cleaned["Income"].to_numpy()
            has_truth = cfg.TARGET in frame.columns
            if has_truth:
                output["actual_response"] = frame[cfg.TARGET].to_numpy()

            targeted_count = int(output["targeted"].sum())
            cols = st.columns(4)
            cols[0].metric("Customers scored", f"{len(output):,}")
            cols[1].metric(
                "Would be targeted",
                f"{targeted_count:,}",
                delta=f"{targeted_count / len(output):.1%} of file",
            )
            cols[2].metric("Contact cost", money(targeted_count * cfg.Z_COST_CONTACT))
            if has_truth:
                hits = int(
                    ((output["targeted"] == 1) & (output["actual_response"] == 1)).sum()
                )
                cols[3].metric(
                    "Net profit",
                    money(hits * cfg.Z_REVENUE - targeted_count * cfg.Z_COST_CONTACT),
                    delta=f"{hits} responders reached",
                )
            else:
                cols[3].metric(
                    "Expected revenue",
                    money(
                        float(
                            probabilities[probabilities >= threshold].sum()
                            * cfg.Z_REVENUE
                        )
                    ),
                )

            # -- interactive scatter ---------------------------------------- #
            subhead("Who the model picks out", "🔍")
            plot_controls = st.columns([1, 1, 1])
            x_choice = plot_controls[0].selectbox(
                "Horizontal axis", ["income", "spending"], index=0, key="batch_x"
            )
            sample_cap = plot_controls[1].slider(
                "Points to plot", 200, min(4000, len(output)),
                min(1500, len(output)), 100, key="batch_points",
                help="Large files are sampled so the chart stays responsive.",
            )
            log_x = plot_controls[2].checkbox("Log horizontal axis", value=False)

            plotted = (
                output.sample(sample_cap, random_state=0)
                if len(output) > sample_cap
                else output
            )
            fig = go.Figure()
            for flag, label, colour in (
                (0, "Not targeted", "#c3d7ef"),
                (1, "Targeted", PRIMARY),
            ):
                part = plotted[plotted["targeted"] == flag]
                fig.add_trace(
                    go.Scattergl(
                        name=label,
                        x=part[x_choice],
                        y=part["response_probability"],
                        mode="markers",
                        marker={
                            "size": 7,
                            "color": colour,
                            "line": {"width": 1, "color": "#ffffff"},
                            "opacity": 0.85,
                        },
                        customdata=part[["expected_value"]],
                        hovertemplate=(
                            f"{x_choice.title()}: %{{x:,.0f}}"
                            "<br>Probability: %{y:.1%}"
                            "<br>Expected value: $%{customdata[0]:,.2f}<extra></extra>"
                        ),
                    )
                )
            fig.add_hline(
                y=threshold,
                line_dash="dash",
                line_color=STATUS["critical"],
                line_width=2,
                annotation_text=f"cutoff {threshold:.2f}",
                annotation_position="top left",
                annotation_font_color=STATUS["critical"],
            )
            fig.update_layout(
                **plotly_layout(
                    title={
                        "text": "Predicted probability against customer value",
                        "font": {"size": 15},
                        "x": 0,
                    },
                    height=320,
                    xaxis={
                        "title": {
                            "text": x_choice.title(),
                            "font": {"size": 12, "color": INK_MUTED},
                        },
                        "gridcolor": GRID,
                        "linecolor": "#c2c2c2",
                        "tickfont": {"color": INK_MUTED, "size": 12},
                        "type": "log" if log_x else "linear",
                    },
                    yaxis={
                        "title": {
                            "text": "Predicted probability",
                            "font": {"size": 12, "color": INK_MUTED},
                        },
                        "gridcolor": GRID,
                        "linecolor": "#c2c2c2",
                        "tickfont": {"color": INK_MUTED, "size": 12},
                        "tickformat": ".0%",
                    },
                )
            )
            st.plotly_chart(fig, width="stretch")
            st.caption(
                "Drag to zoom, double-click to reset. Targeting is not a simple "
                "income cutoff — that is the whole case for a model over a rule."
            )

            # -- decile lift ------------------------------------------------- #
            if has_truth:
                subhead("Does the ranking hold up", "📈")
                deciles = output.assign(
                    decile=pd.qcut(
                        output["response_probability"].rank(method="first"),
                        10,
                        labels=[f"D{i}" for i in range(10, 0, -1)],
                    )
                )
                lift = (
                    deciles.groupby("decile", observed=True)["actual_response"]
                    .mean()
                    .mul(100)
                    .reset_index()
                    .sort_values("decile", ascending=False)
                )
                base = output["actual_response"].mean() * 100

                fig = go.Figure()
                fig.add_trace(
                    go.Bar(
                        x=lift["decile"].astype(str),
                        y=lift["actual_response"],
                        marker_color=PRIMARY,
                        text=[f"{v:.1f}%" for v in lift["actual_response"]],
                        textposition="outside",
                        textfont={"size": 11},
                        hovertemplate="%{x}<br>Actual response rate: %{y:.2f}%<extra></extra>",
                        showlegend=False,
                    )
                )
                fig.add_hline(
                    y=base,
                    line_dash="dash",
                    line_color=INK_MUTED,
                    line_width=1.5,
                    annotation_text=f"overall {base:.1f}%",
                    annotation_position="top right",
                    annotation_font_color=INK_MUTED,
                )
                fig.update_layout(
                    **plotly_layout(
                        title={
                            "text": "Actual response rate by predicted-probability decile",
                            "font": {"size": 15},
                            "x": 0,
                        },
                        height=290,
                        xaxis={
                            "title": {
                                "text": "D1 = highest predicted probability",
                                "font": {"size": 12, "color": INK_MUTED},
                            },
                            "gridcolor": "rgba(0,0,0,0)",
                            "linecolor": "#c2c2c2",
                            "tickfont": {"color": INK_MUTED, "size": 12},
                        },
                        yaxis={
                            "title": {
                                "text": "Actual response rate (%)",
                                "font": {"size": 12, "color": INK_MUTED},
                            },
                            "gridcolor": GRID,
                            "linecolor": "#c2c2c2",
                            "tickfont": {"color": INK_MUTED, "size": 12},
                        },
                    )
                )
                style_bars(fig)
                st.plotly_chart(fig, width="stretch")
                top_lift = lift.iloc[0]["actual_response"] / base if base else float("nan")
                st.caption(
                    f"The top decile responds {top_lift:.1f}x the overall rate. A "
                    "ranking that degrades cleanly from D1 to D10 is the sign the "
                    "probabilities mean something, not just that the labels split."
                )

            # -- table + download -------------------------------------------- #
            subhead("Scored customers", "📋")
            only_targeted = st.checkbox(
                "Show only the customers that would be contacted", value=False
            )
            table = output.sort_values("response_probability", ascending=False)
            if only_targeted:
                table = table[table["targeted"] == 1]
            display = table.assign(
                response_probability=table["response_probability"] * 100
            )
            st.dataframe(
                display,
                width="stretch",
                hide_index=True,
                height=320,
                column_config={
                    "response_probability": st.column_config.ProgressColumn(
                        "Probability", format="%.1f%%", min_value=0.0, max_value=100.0
                    ),
                    "expected_value": st.column_config.NumberColumn(
                        "Expected value", format="$%.2f"
                    ),
                    "income": st.column_config.NumberColumn("Income", format="$%d"),
                    "spending": st.column_config.NumberColumn("Spending", format="$%d"),
                },
            )
            st.download_button(
                "Download scored file (CSV)",
                data=output.to_csv(index=False).encode("utf-8"),
                file_name="marketing_campaign_scored.csv",
                mime="text/csv",
                type="primary",
            )
