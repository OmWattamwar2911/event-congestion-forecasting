"""
STEP 5: The interactive dashboard - THIS is what you demo to judges.

Two tabs:
  1. "Insights" - the historical pattern charts (hotspots, time patterns)
  2. "Predict New Event" - judges/you type in a new event's details and
     the app predicts priority, duration bucket, and recommends manpower
     + barricading + diversion live.

HOW TO RUN:
    cd project
    streamlit run app/dashboard.py
Then open the local URL it prints (usually http://localhost:8501)
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import joblib
import pydeck as pdk
from datetime import datetime

from importlib import import_module
# direct import workaround since filename starts with a digit:
import importlib.util
spec = importlib.util.spec_from_file_location(
    "recommend", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "04_recommend.py")
)
recommend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recommend)

st.set_page_config(page_title="Event-Driven Congestion Forecaster", layout="wide", page_icon="🚦")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------
# LOAD DATA + MODELS (cached so it doesn't reload on every click)
# ----------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE, "data", "clean_events.csv"))
    return df

@st.cache_resource
def load_models():
    clf = joblib.load(os.path.join(BASE, "outputs", "priority_model.joblib"))
    reg = joblib.load(os.path.join(BASE, "outputs", "duration_model.joblib"))
    encoders = joblib.load(os.path.join(BASE, "outputs", "encoders.joblib"))
    target_encoder = joblib.load(os.path.join(BASE, "outputs", "target_encoder.joblib"))
    feature_cols = joblib.load(os.path.join(BASE, "outputs", "feature_cols.joblib"))
    return clf, reg, encoders, target_encoder, feature_cols

df = load_data()
clf, reg, encoders, target_encoder, feature_cols = load_models()

st.title("🚦 Event-Driven Congestion Forecasting System")
st.caption("Built on Bengaluru Traffic Police (ASTRAM) event-log data — Nov 2023 to Apr 2024")

tab1, tab2 = st.tabs(["📊 Historical Insights", "🔮 Predict New Event"])

# ==================================================================
# TAB 1: INSIGHTS
# ==================================================================
with tab1:
    st.subheader("Where and when do congestion-causing events happen?")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total events", f"{len(df):,}")
    col2.metric("Unplanned", f"{(df['event_type']=='unplanned').sum():,}")
    col3.metric("Planned", f"{(df['event_type']=='planned').sum():,}")
    col4.metric("% requiring closure", f"{df['requires_road_closure'].mean()*100:.1f}%")

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.markdown("**Top corridors by event count**")
        top_corr = (
            df[df["corridor"] != "Non-corridor"]["corridor"]
            .value_counts().head(10).sort_values()
        )
        st.bar_chart(top_corr)

        st.markdown("**Event causes**")
        st.bar_chart(df["event_cause"].value_counts().head(10).sort_values())

    with right:
        st.markdown("**Events by hour of day**")
        by_hour = df["hour"].value_counts().sort_index()
        st.bar_chart(by_hour)

        st.markdown("**Events by day of week**")
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        by_day = df["day_of_week"].value_counts().reindex(order)
        st.bar_chart(by_day)

    st.markdown("---")
    st.markdown("**Map: where events are concentrated**")
    st.caption("Sampled for performance. Color = priority (red = High, grey = Low)")

    map_df = df[["latitude", "longitude", "priority", "event_cause"]].dropna().sample(
        min(2000, len(df)), random_state=1
    ).copy()
    map_df["color"] = map_df["priority"].apply(lambda p: [214, 39, 40, 160] if p == "High" else [150, 150, 150, 120])

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[longitude, latitude]",
        get_fill_color="color",
        get_radius=80,
        pickable=True,
    )
    view_state = pdk.ViewState(
        latitude=map_df["latitude"].mean(),
        longitude=map_df["longitude"].mean(),
        zoom=10,
    )
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state,
                              tooltip={"text": "{event_cause} - {priority}"}))

# ==================================================================
# TAB 2: PREDICT NEW EVENT
# ==================================================================
with tab2:
    st.subheader("Simulate a new event report")
    st.caption("Fill in details as a traffic controller would when logging a new incident. "
               "The system predicts severity and recommends a response.")

    c1, c2, c3 = st.columns(3)

    with c1:
        event_type_in = st.selectbox("Event type", sorted(df["event_type"].dropna().unique()))
        event_cause_in = st.selectbox("Event cause", sorted(df["event_cause"].dropna().unique()))
        veh_type_in = st.selectbox("Vehicle type involved (if any)",
                                     sorted(df["veh_type"].dropna().unique().tolist()) + ["Unknown"])

    with c2:
        zone_in = st.selectbox("Zone", sorted(df["zone"].dropna().unique()))
        day_in = st.selectbox("Day of week", ["Monday", "Tuesday", "Wednesday", "Thursday",
                                                "Friday", "Saturday", "Sunday"])
        hour_in = st.slider("Hour reported (24h)", 0, 23, 18)

    with c3:
        closure_in = st.radio("Does it require road closure?", ["No", "Yes"])
        st.markdown("&nbsp;")
        predict_btn = st.button("🔮 Predict Impact & Recommend Response", type="primary", use_container_width=True)

    if predict_btn:
        # ---- Build the single-row input the model expects ----
        is_weekend = day_in in ("Saturday", "Sunday")
        is_rush = (8 <= hour_in <= 11) or (17 <= hour_in <= 21)
        requires_closure_bool = closure_in == "Yes"

        row = {
            "event_type": event_type_in,
            "event_cause": event_cause_in,
            "zone": zone_in,
            "hour": hour_in,
            "day_of_week": day_in,
            "is_weekend": int(is_weekend),
            "is_rush_hour": int(is_rush),
            "requires_road_closure": int(requires_closure_bool),
            "veh_type": veh_type_in,
        }
        input_df = pd.DataFrame([row])

        # Encode categoricals using the SAME encoders from training.
        # If the app sees a category the model never trained on, fall
        # back to -1 (a safe "unknown" code) rather than crashing.
        for c in ["event_type", "event_cause", "zone", "day_of_week", "veh_type"]:
            le = encoders[c]
            input_df[c] = input_df[c].astype(str).apply(
                lambda v: le.transform([v])[0] if v in le.classes_ else -1
            )

        input_df = input_df[feature_cols]

        # ---- Predict priority ----
        pred_class = clf.predict(input_df)[0]
        pred_proba = clf.predict_proba(input_df)[0]
        priority_label = target_encoder.inverse_transform([pred_class])[0]
        confidence = max(pred_proba) * 100

        # ---- Predict duration ----
        pred_minutes = reg.predict(input_df)[0]
        duration_bucket = recommend.duration_to_bucket(pred_minutes)

        # ---- Get recommendation ----
        rec = recommend.recommend_response(
            event_cause=event_cause_in,
            priority=priority_label,
            requires_closure=requires_closure_bool,
            duration_bucket=duration_bucket,
        )

        st.markdown("---")
        st.markdown("### Prediction Results")

        r1, r2, r3 = st.columns(3)
        priority_color = "🔴" if priority_label == "High" else "🟢"
        r1.metric("Predicted Priority", f"{priority_color} {priority_label}", f"{confidence:.0f}% confidence")
        r2.metric("Estimated Duration", duration_bucket)
        r3.metric("Road Closure", "Yes" if requires_closure_bool else "No")

        st.markdown("### Recommended Response")
        rc1, rc2, rc3 = st.columns(3)
        rc1.info(f"**Manpower**\n\n{rec['manpower']}")
        rc2.warning(f"**Barricading**\n\n{rec['barricading']}")
        rc3.success(f"**Diversion**\n\n{rec['diversion']}")

        with st.expander("Why this recommendation? (reasoning)"):
            for r in rec["reasoning"]:
                st.write(f"- {r}")
            st.caption(
                "Priority and duration are predicted by a Random Forest model trained on "
                "historical event patterns (cause, time, zone, vehicle type). Manpower/"
                "barricading/diversion guidance is a transparent rule engine built on top "
                "of that prediction, since deployment-count ground truth isn't present in "
                "the source data."
            )

st.markdown("---")
st.caption("Prototype built for hackathon demo purposes. Predictions are estimates based on "
           "historical patterns, not guarantees - always defer to on-ground officer judgment.")
