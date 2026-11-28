"""Score a single customer from a form, or a whole file at once."""

from __future__ import annotations

import io
from datetime import date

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
# Single customer
# --------------------------------------------------------------------------- #
with single_tab:
    st.caption(
        "Enter raw customer attributes — age, tenure, spending and campaign "
        "history. The 17 model features are derived from these by the same code "
        "that produced the training set."
    )

    with st.form("single_customer"):
        subhead("Demographics", "👤")
        row = st.columns(4)
        year_birth = row[0].number_input("Year of birth", 1940, 2000, 1970, step=1)
        education = row[1].selectbox(
            "Education", list(cfg.EDUCATION_MAP.keys()), index=1
        )
        marital = row[2].selectbox("Marital status", cfg.MARITAL_CATEGORIES, index=1)
        income = row[3].number_input(
            "Yearly income (USD)", 0, 200_000, 52_000, step=1_000
        )

        row = st.columns(4)
        kidhome = row[0].number_input("Children at home", 0, 3, 0, step=1)
        teenhome = row[1].number_input("Teenagers at home", 0, 3, 0, step=1)
        dt_customer = row[2].date_input(
            "Customer since",
            value=date(2013, 1, 15),
            min_value=date(2012, 1, 1),
            max_value=date(2014, 12, 31),
            help="Tenure is measured against 2014, the year the data was collected.",
        )
        recency = row[3].number_input(
            "Days since last purchase", 0, 120, 30, step=1
        )

        subhead("Spending over the last two years (USD)", "🛒")
        row = st.columns(6)
        mnt_wines = row[0].number_input("Wines", 0, 2000, 300, step=10)
        mnt_fruits = row[1].number_input("Fruits", 0, 300, 25, step=5)
        mnt_meat = row[2].number_input("Meat", 0, 2000, 160, step=10)
        mnt_fish = row[3].number_input("Fish", 0, 300, 35, step=5)
        mnt_sweet = row[4].number_input("Sweets", 0, 300, 27, step=5)
        mnt_gold = row[5].number_input("Gold", 0, 400, 44, step=5)

        subhead("Purchases by channel", "📦")
        row = st.columns(5)
        num_deals = row[0].number_input("Deal purchases", 0, 20, 2, step=1)
        num_web = row[1].number_input("Web purchases", 0, 30, 4, step=1)
        num_catalog = row[2].number_input("Catalog purchases", 0, 30, 2, step=1)
        num_store = row[3].number_input("Store purchases", 0, 15, 5, step=1)
        num_visits = row[4].number_input("Web visits / month", 0, 20, 5, step=1)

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
        customer = pd.DataFrame(
            [
                {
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
            ]
        )

        features = preprocessor.transform(customer)
        probability = float(model.predict_proba(features)[0, 1])
        targeted = probability >= threshold

        st.session_state["last_prediction"] = {
            "features": features,
            "probability": probability,
            "threshold": threshold,
        }

        left, right = st.columns([1.1, 1])

        with left:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    number={"suffix": "%", "font": {"size": 42, "color": INK}},
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "tickwidth": 1,
                            "tickcolor": INK_MUTED,
                            "tickfont": {"size": 11, "color": INK_MUTED},
                        },
                        "bar": {"color": PRIMARY, "thickness": 0.72},
                        "bgcolor": "#f0f0f0",
                        "borderwidth": 0,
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
                    height=235,
                )
            )
            st.plotly_chart(gauge, width="stretch")
            st.caption(
                f"The red marker is the current decision threshold "
                f"({threshold:.0%})."
            )

        with right:
            if targeted:
                st.success(
                    f"**Target this customer.** Predicted probability "
                    f"{probability:.1%} is at or above the {threshold:.0%} cutoff."
                )
            else:
                st.info(
                    f"**Skip this customer.** Predicted probability "
                    f"{probability:.1%} is below the {threshold:.0%} cutoff."
                )

            expected = probability * cfg.Z_REVENUE - cfg.Z_COST_CONTACT
            st.metric(
                "Expected value of contacting",
                money(expected),
                help=(
                    f"probability x ${cfg.Z_REVENUE} revenue "
                    f"- ${cfg.Z_COST_CONTACT} contact cost"
                ),
            )
            st.caption(
                "Positive expected value means the contact pays for itself on "
                "average, which happens from roughly "
                f"{cfg.Z_COST_CONTACT / cfg.Z_REVENUE:.0%} probability upward."
            )

        with st.expander("Why this score — top contributing features"):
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
                    .tail(10)
                )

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
                        hovertemplate="%{y}<br>SHAP: %{x:+.4f}<extra></extra>",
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
                        height=330,
                        margin={"l": 10, "r": 70, "t": 52, "b": 44},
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
                            "gridcolor": "rgba(0,0,0,0)",
                            "linecolor": "#c2c2c2",
                            "tickfont": {"color": INK_MUTED, "size": 12},
                        },
                    )
                )
                style_bars(fig)
                st.plotly_chart(fig, width="stretch")
                st.caption(
                    "Blue pushes the prediction toward responding, red away from "
                    "it. Values are on the transformed feature scale, so read the "
                    "direction rather than the magnitude."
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

            scored = data_mod.clean(frame)
            features = preprocessor.transform(scored)
            probabilities = model.predict_proba(features)[:, 1]

            output = pd.DataFrame()
            if cfg.ID_COL in frame.columns:
                output[cfg.ID_COL] = frame[cfg.ID_COL].to_numpy()
            output["response_probability"] = probabilities.round(4)
            output["targeted"] = (probabilities >= threshold).astype(int)
            output["expected_value"] = (
                probabilities * cfg.Z_REVENUE - cfg.Z_COST_CONTACT
            ).round(2)
            if cfg.TARGET in frame.columns:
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
            if cfg.TARGET in frame.columns:
                hits = int(
                    ((output["targeted"] == 1) & (output["actual_response"] == 1)).sum()
                )
                revenue = hits * cfg.Z_REVENUE
                cols[3].metric(
                    "Net profit",
                    money(revenue - targeted_count * cfg.Z_COST_CONTACT),
                    delta=f"{hits} responders reached",
                )
            else:
                cols[3].metric(
                    "Expected revenue",
                    money(float(probabilities[probabilities >= threshold].sum() * cfg.Z_REVENUE)),
                )

            subhead("Probability distribution", "📊")
            fig = go.Figure()
            fig.add_trace(
                go.Histogram(
                    x=probabilities,
                    nbinsx=40,
                    marker_color=PRIMARY,
                    marker_line_color="#ffffff",
                    marker_line_width=2,
                    hovertemplate="Probability %{x:.2f}<br>%{y} customers<extra></extra>",
                    showlegend=False,
                )
            )
            fig.add_vline(
                x=threshold,
                line_dash="dash",
                line_color=STATUS["critical"],
                line_width=2,
                annotation_text=f"threshold {threshold:.2f}",
                annotation_position="top right",
                annotation_font_color=STATUS["critical"],
            )
            fig.update_layout(
                **plotly_layout(
                    title={
                        "text": "Predicted probability across the uploaded file",
                        "font": {"size": 15},
                        "x": 0,
                    },
                    height=270,
                    xaxis={
                        "title": {
                            "text": "Predicted response probability",
                            "font": {"size": 12, "color": INK_MUTED},
                        },
                        "gridcolor": GRID,
                        "linecolor": "#c2c2c2",
                        "tickfont": {"color": INK_MUTED, "size": 12},
                    },
                    yaxis={
                        "title": {"text": "Customers", "font": {"size": 12, "color": INK_MUTED}},
                        "gridcolor": GRID,
                        "linecolor": "#c2c2c2",
                        "tickfont": {"color": INK_MUTED, "size": 12},
                    },
                )
            )
            st.plotly_chart(fig, width="stretch")

            subhead("Scored customers", "📋")
            st.dataframe(
                output.sort_values("response_probability", ascending=False),
                width="stretch",
                hide_index=True,
                height=320,
            )
            st.download_button(
                "Download scored file (CSV)",
                data=output.to_csv(index=False).encode("utf-8"),
                file_name="marketing_campaign_scored.csv",
                mime="text/csv",
                type="primary",
            )
