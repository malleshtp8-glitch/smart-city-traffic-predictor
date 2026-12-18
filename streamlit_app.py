from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "six_city_all_areas_demo_dataset.csv"
MODEL_PATH = PROJECT_DIR / "models" / "traffic_model.joblib"


@st.cache_data
def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    return data


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def congestion_color(level: str) -> str:
    return {"Low": "#38c98a", "Medium": "#f5b73c", "High": "#ff5a67"}[level]


st.set_page_config(
    page_title="PulseGrid Traffic Command",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700;800&display=swap');
    :root { --pulse-cyan:#67d9df; --pulse-green:#38c98a; --pulse-red:#ff5a67; }
    html, body, [class*="css"] { font-family:"Manrope",sans-serif; }
    [data-testid="stAppViewContainer"] {
      background: radial-gradient(circle at 85% 0%, #17343d 0, #0b171e 26%, #081217 70%);
      color:#edf7f8;
    }
    [data-testid="stHeader"] { background:transparent; }
    [data-testid="stSidebar"] {
      background:linear-gradient(180deg,#0d2027,#09151a);
      border-right:1px solid rgba(180,225,230,.09);
    }
    [data-testid="stSidebar"] * { color:#c8dadd; }
    [data-testid="stMetric"] {
      background:rgba(15,36,43,.82);
      border:1px solid rgba(153,220,225,.11);
      border-radius:14px;
      padding:15px 16px;
      box-shadow:0 12px 28px rgba(0,0,0,.12);
    }
    [data-testid="stMetricLabel"] { color:#8fa9ad !important; }
    [data-testid="stMetricValue"] { color:#f4fbfb !important; }
    .block-container { padding-top:1.4rem; padding-bottom:2.5rem; max-width:1450px; }
    .brand { display:flex; align-items:center; gap:12px; margin-bottom:18px; }
    .brand-mark {
      display:grid; width:42px; height:42px; border-radius:11px;
      background:linear-gradient(135deg,#67d9df,#38c98a); color:#092027;
      place-items:center; font-weight:800; letter-spacing:-1px;
    }
    .brand-name { font-size:18px; font-weight:800; line-height:1.1; color:#effafa; }
    .brand-name span { display:block; color:#78a0a5; font-size:10px; letter-spacing:.18em; margin-top:5px; }
    .hero {
      display:flex; justify-content:space-between; align-items:flex-end;
      padding:6px 2px 20px; border-bottom:1px solid rgba(169,215,219,.09); margin-bottom:18px;
    }
    .hero h1 { margin:0; font-size:31px; letter-spacing:-1.2px; color:#f4fbfb; }
    .hero p { margin:7px 0 0; color:#86a4a8; font-size:13px; }
    .live-pill {
      border:1px solid rgba(56,201,138,.24); background:rgba(56,201,138,.08);
      border-radius:999px; color:#83dfb5; padding:8px 12px; font-size:11px; font-weight:800;
      letter-spacing:.08em;
    }
    .section-label { color:#89a6aa; font-size:10px; letter-spacing:.16em; font-weight:800; margin:6px 0 10px; }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div { background:#10242b !important; border-color:#29454b !important; }
    [data-testid="stDataFrame"] { border:1px solid rgba(153,220,225,.09); border-radius:12px; overflow:hidden; }
    [data-testid="stTabs"] [role="tablist"] { gap:8px; border-bottom:1px solid rgba(169,215,219,.09); }
    [data-testid="stTabs"] [role="tab"] { color:#91aaad; }
    [data-testid="stTabs"] [aria-selected="true"] { color:#67d9df; }
    .risk-card {
      border-radius:14px; padding:18px; background:rgba(15,36,43,.82);
      border:1px solid rgba(153,220,225,.11); min-height:138px;
    }
    .risk-card .label { color:#8fa9ad; font-size:11px; text-transform:uppercase; letter-spacing:.11em; }
    .risk-card .value { color:#f4fbfb; font-size:25px; font-weight:800; margin:8px 0 4px; }
    .risk-card .detail { color:#9fb6b9; font-size:12px; line-height:1.55; }
    .demo-note { color:#718f93; font-size:10px; margin-top:18px; }
    </style>
    """,
    unsafe_allow_html=True,
)

data = load_data()
bundle = load_model()
cities = sorted(data["city"].unique())

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark">PG</div>'
        '<div class="brand-name">PulseGrid<span>TRAFFIC COMMAND</span></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-label">NETWORK SCOPE</div>', unsafe_allow_html=True)
    city = st.selectbox("City", cities, index=cities.index("Bengaluru"))

    city_rows = data[data["city"] == city]
    areas = sorted(city_rows["area"].unique())
    area = st.selectbox("Focus area", ["All areas"] + areas)

    st.markdown('<div class="section-label">TIME WINDOW</div>', unsafe_allow_html=True)
    selected_hour = st.slider("Hour", 0, 23, 9)
    day = st.slider("Day index", 0, 6, 1)

    st.markdown('<div class="section-label">MODEL INPUTS</div>', unsafe_allow_html=True)
    rainfall = st.slider("Rainfall (mm)", 0.0, 20.0, 0.5, 0.1)
    st.caption("Synthetic operational view")

latest = (
    city_rows.sort_values("timestamp")
    .groupby(["area", "road_id"], as_index=False)
    .tail(1)
)
filtered = latest if area == "All areas" else latest[latest["area"] == area]

st.markdown(
    f'<div class="hero"><div><h1>City mobility pulse</h1>'
    f'<p>{city} · 30-day synthetic network · refreshed from local dataset</p></div>'
    '<div class="live-pill">DEMO NETWORK ACTIVE</div></div>',
    unsafe_allow_html=True,
)

high_count = int((filtered["congestion_level"] == "High").sum())
medium_count = int((filtered["congestion_level"] == "Medium").sum())
avg_speed = float(filtered["avg_speed_kmph"].mean())
avg_vehicles = int(filtered["vehicle_count_estimated"].mean())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Network speed", f"{avg_speed:.1f} km/h", f"{len(filtered)} active areas")
k2.metric("High congestion", str(high_count), "areas", delta_color="inverse")
k3.metric("Medium congestion", str(medium_count), "areas")
k4.metric("Est. vehicles", f"{avg_vehicles:,}", "latest hour")

if bundle and (bundle.get("cv_metrics") or bundle.get("model_metrics")):
    st.subheader("Model comparison")
    cv_metrics = bundle.get("cv_metrics") or bundle.get("model_metrics", {})
    test_metrics = bundle.get("test_metrics", {})
    split_info = bundle.get("split_info", {})
    st.caption(
        f"Training-split 3-fold stratified CV vs. independent 20% stratified test set "
        f"({split_info.get('train_samples', '--'):,} train / {split_info.get('test_samples', '--'):,} test). "
        f"Selected model: {bundle.get('model_name')} (highest CV balanced accuracy)."
    )
    rows = []
    for name, metrics in cv_metrics.items():
        test = test_metrics.get(name, {})
        rows.append({
            "Model": name,
            "CV Accuracy": round(float(metrics.get("accuracy", 0)), 4),
            "CV Balanced Accuracy": round(float(metrics.get("balanced_accuracy", 0)), 4),
            "Test Accuracy": round(float(test["accuracy"]), 4) if "accuracy" in test else None,
            "Test Balanced Accuracy": round(float(test["balanced_accuracy"]), 4) if "balanced_accuracy" in test else None,
            "Selected": name == bundle.get("model_name"),
        })
    model_comparison = pd.DataFrame(rows).set_index("Model").sort_values(
        "CV Balanced Accuracy",
        ascending=False,
    )
    st.dataframe(
        model_comparison,
        width="stretch",
        hide_index=False,
    )
else:
    st.info("Run train_model.py to train and compare the three traffic classifiers.")

overview, signals, explorer, scenario, evaluation = st.tabs(
    ["Network overview", "Peak signals", "Area explorer", "What-if lab", "Model evaluation"]
)

with overview:
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        st.markdown('<div class="section-label">AREA PRESSURE MAP</div>', unsafe_allow_html=True)
        map_data = filtered[["latitude", "longitude"]].rename(
            columns={"latitude": "lat", "longitude": "lon"}
        )
        st.map(map_data, size=90, zoom=10, color="#67d9df")
    with right:
        st.markdown('<div class="section-label">CONGESTION DISTRIBUTION</div>', unsafe_allow_html=True)
        distribution = filtered["congestion_level"].value_counts().reindex(
            ["Low", "Medium", "High"], fill_value=0
        )
        st.bar_chart(distribution, horizontal=True, color="#67d9df")

        if not filtered.empty:
            busiest = filtered.sort_values(
                ["vehicle_count_estimated", "avg_speed_kmph"],
                ascending=[False, True],
            ).iloc[0]
            st.markdown(
                f'<div class="risk-card"><div class="label">Highest-pressure area</div>'
                f'<div class="value">{busiest["area"]}</div>'
                f'<div class="detail">{int(busiest["vehicle_count_estimated"]):,} estimated vehicles<br>'
                f'{float(busiest["avg_speed_kmph"]):.1f} km/h average speed</div></div>',
                unsafe_allow_html=True,
            )

with signals:
    signal_rows = city_rows if area == "All areas" else city_rows[city_rows["area"] == area]
    hourly = (
        signal_rows.assign(
            high=signal_rows["congestion_level"].eq("High")
        )
        .groupby("hour")
        .agg(
            High_share=("high", lambda values: round(float(values.mean() * 100), 1)),
            Avg_speed=("avg_speed_kmph", "mean"),
            Avg_vehicles=("vehicle_count_estimated", "mean"),
        )
        .reset_index()
        .sort_values("hour")
    )
    c1, c2 = st.columns([1.4, 1], gap="large")
    with c1:
        st.markdown('<div class="section-label">HIGH-CONGESTION SHARE BY HOUR</div>', unsafe_allow_html=True)
        st.line_chart(hourly, x="hour", y="High_share", color="#ff5a67")
    with c2:
        peak_hour = int(hourly.sort_values("High_share", ascending=False).iloc[0]["hour"])
        peak_share = float(hourly.sort_values("High_share", ascending=False).iloc[0]["High_share"])
        st.markdown(
            f'<div class="risk-card"><div class="label">Estimated pressure peak</div>'
            f'<div class="value">{peak_hour:02d}:00</div>'
            f'<div class="detail">{peak_share:.1f}% of samples are High congestion<br>'
            'Synthetic pattern, not a live forecast</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="section-label">HOURLY SPEED TREND</div>', unsafe_allow_html=True)
        st.area_chart(hourly, x="hour", y="Avg_speed", color="#67d9df")

with explorer:
    st.markdown('<div class="section-label">LATEST AREA TELEMETRY</div>', unsafe_allow_html=True)
    table = filtered.copy()
    table["Timestamp"] = table["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    table = table.rename(
        columns={
            "area": "Area",
            "road_id": "Road",
            "vehicle_count_estimated": "Vehicles",
            "avg_speed_kmph": "Speed km/h",
            "free_flow_speed_kmph_reference": "Free-flow km/h",
            "rainfall_mm_synthetic": "Rainfall mm",
            "congestion_level": "Congestion",
        }
    )
    st.dataframe(
        table[
            ["Area", "Road", "Timestamp", "Vehicles", "Speed km/h",
             "Free-flow km/h", "Rainfall mm", "Congestion"]
        ],
        width="stretch",
        hide_index=True,
    )

with scenario:
    st.markdown('<div class="section-label">TRAFFIC RESPONSE SIMULATION</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    with s1:
        vehicle_count = st.number_input("Vehicles", 0, 5000, int(avg_vehicles), 50)
    with s2:
        diverted = st.slider("Diversion", 0, 50, 15)
    with s3:
        waiting = st.number_input("Estimated waiting (min)", 0, 120, 12)

    remaining = int(vehicle_count * (1 - diverted / 100))
    reduction = vehicle_count - remaining
    relief = round(waiting * diverted / 100, 1)
    m1, m2, m3 = st.columns(3)
    m1.metric("Remaining vehicles", f"{remaining:,}", f"-{reduction:,}")
    m2.metric("Diversion effort", f"{diverted}%")
    m3.metric("Estimated waiting relief", f"{relief:.1f} min")

    st.caption(
        "Illustrative scenario only: the result is a simple volume reduction, "
        "not a calibrated traffic-control forecast."
    )

with evaluation:
    st.markdown('<div class="section-label">INDEPENDENT TEST-SET EVALUATION</div>', unsafe_allow_html=True)
    if not bundle:
        st.info("Run train_model.py to generate model evaluation artifacts.")
    else:
        selected_name = bundle.get("model_name", "Selected model")
        selected_model = bundle["model"]
        st.caption(
            f"Selected model: **{selected_name}** · Evaluated on an independent stratified 20% holdout "
            "split with preprocessing fit only on training data. Synthetic dataset only (not real-world traffic data)."
        )

        ev1, ev2 = st.columns(2, gap="large")
        with ev1:
            st.markdown('<div class="section-label">CONFUSION MATRIX (ACTUAL VS. PREDICTED)</div>', unsafe_allow_html=True)
            cm_data = bundle.get("confusion_matrix", {})
            cm_labels = cm_data.get("labels", ["Low", "Medium", "High"])
            cm_matrix = cm_data.get("matrix", [])
            if cm_matrix:
                cm_df = pd.DataFrame(
                    cm_matrix,
                    index=[f"Actual: {label}" for label in cm_labels],
                    columns=[f"Pred: {label}" for label in cm_labels],
                )
                st.dataframe(cm_df, width="stretch")
            else:
                st.info("Confusion matrix unavailable. Re-run train_model.py.")

        with ev2:
            st.markdown('<div class="section-label">CLASSIFICATION REPORT</div>', unsafe_allow_html=True)
            report = bundle.get("classification_report", {})
            per_class = report.get("per_class", {})
            if per_class:
                rep_rows = []
                for label in ["Low", "Medium", "High"]:
                    if label in per_class:
                        m = per_class[label]
                        rep_rows.append({
                            "Class": label,
                            "Precision": round(float(m["precision"]), 3),
                            "Recall": round(float(m["recall"]), 3),
                            "F1-Score": round(float(m["f1_score"]), 3),
                            "Support": int(m["support"]),
                        })
                for avg_key, avg_label in [("macro_avg", "Macro Avg"), ("weighted_avg", "Weighted Avg")]:
                    if avg_key in report:
                        m = report[avg_key]
                        rep_rows.append({
                            "Class": avg_label,
                            "Precision": round(float(m["precision"]), 3),
                            "Recall": round(float(m["recall"]), 3),
                            "F1-Score": round(float(m["f1_score"]), 3),
                            "Support": int(m["support"]),
                        })
                st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)
            else:
                st.info("Classification report unavailable. Re-run train_model.py.")

        st.markdown('<div class="section-label">LIVE PREDICTION & PROBABILITY ESTIMATES</div>', unsafe_allow_html=True)
        p1, p2, p3 = st.columns(3)
        with p1:
            pred_speed = st.number_input("Average speed (km/h)", 0.0, 150.0, round(avg_speed, 1), 1.0)
        with p2:
            default_free = float(filtered["free_flow_speed_kmph_reference"].mean()) if not filtered.empty else 50.0
            pred_free = st.number_input("Free-flow speed (km/h)", 0.0, 150.0, round(default_free, 1), 1.0)
        with p3:
            pred_vehicles = st.number_input("Estimated vehicles", 0, 5000, int(avg_vehicles), 25)

        sample_input = pd.DataFrame([{
            "avg_speed_kmph": pred_speed,
            "free_flow_speed_kmph_reference": pred_free,
            "hour": selected_hour,
            "day_of_week": day,
            "rainfall_mm_synthetic": rainfall,
            "vehicle_count_estimated": pred_vehicles,
        }], columns=bundle["features"])
        pred_idx = int(selected_model.predict(sample_input)[0])
        pred_label = str(bundle["classes"][pred_idx])
        st.markdown(f"**Predicted congestion class:** `{pred_label}` (using **{selected_name}**)")

        if hasattr(selected_model, "predict_proba"):
            raw_probs = selected_model.predict_proba(sample_input)[0]
            prob_map = {
                str(bundle["classes"][int(cid)]): float(prob)
                for cid, prob in zip(selected_model.classes_, raw_probs)
            }
            prob_df = pd.DataFrame({
                "Class": ["Low", "Medium", "High"],
                "Probability": [round(prob_map.get(lbl, 0.0), 3) for lbl in ["Low", "Medium", "High"]],
            }).set_index("Class")
            st.bar_chart(prob_df, horizontal=True, color="#67d9df")
            st.caption("Class probabilities are model estimates, not guaranteed outcomes.")
        else:
            st.info("Probability estimates are not supported by the selected model.")

        st.markdown('<div class="section-label">FEATURE ANALYSIS (SPEARMAN & RANDOM FOREST IMPORTANCE)</div>', unsafe_allow_html=True)
        feature_cols = bundle["features"]
        target_rank = data["congestion_level"].map({"Low": 0, "Medium": 1, "High": 2})
        spearman_rows = {
            feat: round(float(data[feat].rank().corr(target_rank.rank())), 3)
            for feat in feature_cols
        }
        rf_model = bundle.get("models", {}).get("Random Forest")
        rf_imp = (
            dict(zip(feature_cols, rf_model.feature_importances_))
            if rf_model is not None and hasattr(rf_model, "feature_importances_")
            else {}
        )
        fa_df = pd.DataFrame([
            {
                "Feature": feat,
                "Spearman Correlation": spearman_rows.get(feat),
                "RF Importance": round(float(rf_imp[feat]), 4) if feat in rf_imp else None,
            }
            for feat in feature_cols
        ]).sort_values("RF Importance", ascending=False)
        st.dataframe(fa_df, width="stretch", hide_index=True)
        st.caption(
            "Top-ranked features (`avg_speed_kmph`, `vehicle_count_estimated`, `free_flow_speed_kmph_reference`) "
            "reflect speed drops and vehicle density in the synthetic dataset. Spearman correlation measures monotonic "
            "association, not causation. All 6 features are retained."
        )

st.markdown(
    '<div class="demo-note">PULSEGRID DEMO · Synthetic records only · '
    'No live traffic, emergency response, or real-world routing authority</div>',
    unsafe_allow_html=True,
)
