from pathlib import Path
import math
import os

from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS
import joblib
import pandas as pd
import requests
from dotenv import load_dotenv

import assistant_engine

app = Flask(__name__, static_folder="static")
app.json.sort_keys = False
CORS(app)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "six_city_all_areas_demo_dataset.csv"
MODEL_PATH = PROJECT_DIR / "models" / "traffic_model.joblib"
load_dotenv(PROJECT_DIR / ".env")
bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def load_model():
    global bundle
    if bundle is None and MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
    return bundle


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset not found in data folder")
    return pd.read_csv(DATA_PATH)


@app.get("/")
def home():
    return send_from_directory("static", "index.html")


@app.get("/api/cities")
def cities():
    df = load_data()
    result = {}
    for city, group in df.groupby("city"):
        areas = group[["area", "road_id", "latitude", "longitude"]].drop_duplicates()
        result[str(city)] = areas.to_dict("records")
    return jsonify(result)


@app.get("/api/eda")
def exploratory_analysis():
    df = load_data()
    column_count = len(df.columns)
    feature_columns = [
        "avg_speed_kmph",
        "free_flow_speed_kmph_reference",
        "hour",
        "day_of_week",
        "rainfall_mm_synthetic",
        "vehicle_count_estimated",
    ]
    target_rank = df["congestion_level"].map({"Low": 0, "Medium": 1, "High": 2})
    associations = []
    for feature in feature_columns:
        correlation = df[feature].rank().corr(target_rank.rank())
        associations.append({
            "feature": feature,
            "spearman_correlation": round(float(correlation), 3),
        })
    associations.sort(
        key=lambda item: abs(item["spearman_correlation"]),
        reverse=True,
    )

    df["_high_congestion"] = (df["congestion_level"] == "High").astype(int)
    hourly = (
        df.groupby("hour")
        .agg(
            sample_count=("congestion_level", "size"),
            high_count=("_high_congestion", "sum"),
        )
        .reset_index()
    )
    hourly["high_percent"] = (
        hourly["high_count"] / hourly["sample_count"] * 100
    ).round(1)

    required_columns = feature_columns + ["congestion_level"]
    timestamps = pd.to_datetime(df["timestamp"], errors="coerce")
    range_issues = {
        "negative_speed": int((df["avg_speed_kmph"] < 0).sum()),
        "negative_vehicles": int((df["vehicle_count_estimated"] < 0).sum()),
        "negative_rainfall": int((df["rainfall_mm_synthetic"] < 0).sum()),
        "invalid_hour": int((~df["hour"].between(0, 23)).sum()),
        "invalid_day_of_week": int((~df["day_of_week"].between(0, 6)).sum()),
    }

    model_bundle = load_model()
    importances = []
    if model_bundle is not None:
        rf_model = model_bundle.get("models", {}).get("Random Forest")
        if rf_model is None and hasattr(model_bundle["model"], "feature_importances_"):
            rf_model = model_bundle["model"]
        if rf_model is not None and hasattr(rf_model, "feature_importances_"):
            importance_by_feature = zip(
                model_bundle["features"],
                rf_model.feature_importances_,
            )
            importances = [
                {"feature": feature, "importance": round(float(importance), 4)}
                for feature, importance in sorted(
                    importance_by_feature,
                    key=lambda item: item[1],
                    reverse=True,
                )
            ]

    feature_descriptions = {
        "avg_speed_kmph": "Lower average vehicle speeds strongly align with higher congestion levels in the synthetic dataset.",
        "vehicle_count_estimated": "Higher estimated vehicle counts are associated with heavier road occupancy and elevated congestion.",
        "free_flow_speed_kmph_reference": "Provides the baseline road speed reference used to contextualize current speed drops.",
        "hour": "Captures recurring daily rush-hour patterns across morning and evening windows.",
        "rainfall_mm_synthetic": "Synthetic rainfall indicator that can coincide with slower speeds during wet periods.",
        "day_of_week": "Distinguishes weekday commuter patterns from weekend traffic levels.",
    }
    top_ranked_features = [item["feature"] for item in importances[:3]] or [
        item["feature"] for item in associations[:3]
    ]
    top_feature_explanations = [
        {
            "feature": feature,
            "explanation": feature_descriptions.get(
                feature, "Contributes to congestion classification."
            ),
        }
        for feature in top_ranked_features
    ]

    return jsonify({
        "record_count": int(len(df)),
        "column_count": int(column_count),
        "city_count": int(df["city"].nunique()),
        "area_count": int(df[["city", "area"]].drop_duplicates().shape[0]),
        "missing_training_rows": int(df[required_columns].isna().any(axis=1).sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "invalid_timestamps": int(timestamps.isna().sum()),
        "range_issues": range_issues,
        "class_distribution": [
            {
                "label": label,
                "count": int(count),
                "percent": round(float(count / len(df) * 100), 1),
            }
            for label, count in df["congestion_level"].value_counts().items()
        ],
        "hourly_high_congestion": hourly.to_dict("records"),
        "feature_associations": associations,
        "feature_importances": importances,
        "top_feature_explanations": top_feature_explanations,
        "trained_features": model_bundle["features"] if model_bundle else [],
        "cleaning_method": "Training rows with missing feature/label values are dropped with dropna().",
        "scaling_method": (
            "Tree-based models (Random Forest, Decision Tree) use original numeric scales; "
            "Logistic Regression uses StandardScaler inside a Pipeline fit only on training data. "
            "The target label is encoded with LabelEncoder."
        ),
        "selection_method": (
            "Random Forest feature importance is provided as a ranking diagnostic; "
            "all 6 trained features are retained and no features are automatically removed."
        ),
        "note": (
            "EDA describes the included synthetic demonstration dataset (not real-world traffic data). "
            "Spearman correlations and feature importances show associations, not causal findings."
        ),
    })


@app.get("/api/traffic")
def traffic():
    city = request.args.get("city", "Bengaluru")
    df = load_data()
    if city not in df["city"].unique():
        return jsonify({"error": "Unknown city"}), 400
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    latest = (
        df[df["city"] == city]
        .dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .groupby(["area", "road_id"], as_index=False)
        .tail(1)
    )
    columns = [
        "city", "area", "road_id", "timestamp", "vehicle_count_estimated",
        "avg_speed_kmph", "free_flow_speed_kmph_reference", "rainfall_mm_synthetic",
        "congestion_level", "data_source", "record_type",
    ]
    return jsonify(latest[columns].to_dict("records"))


@app.get("/api/peak-hours")
def peak_hours():
    city = request.args.get("city", "Bengaluru")
    areas = request.args.getlist("area")
    df = load_data()
    city_rows = df[df["city"] == city]
    if city_rows.empty:
        return jsonify({"error": "Unknown city"}), 400
    if areas:
        city_rows = city_rows[city_rows["area"].isin(areas)]
    if city_rows.empty:
        return jsonify({"error": "No traffic samples were found for the selected areas."}), 404

    timestamps = pd.to_datetime(city_rows["timestamp"], errors="coerce")
    city_rows = city_rows.loc[timestamps.notna()].copy()
    city_rows["hour"] = timestamps.loc[timestamps.notna()].dt.hour
    hourly = (
        city_rows.groupby("hour")
        .agg(
            average_speed_kmph=("avg_speed_kmph", "mean"),
            average_free_flow_speed_kmph=("free_flow_speed_kmph_reference", "mean"),
            average_vehicle_count=("vehicle_count_estimated", "mean"),
            average_rainfall_mm=("rainfall_mm_synthetic", "mean"),
            high_congestion_percent=(
                "congestion_level",
                lambda levels: float((levels == "High").mean() * 100),
            ),
            sample_count=("congestion_level", "size"),
        )
        .reset_index()
    )
    if hourly.empty:
        return jsonify({"error": "No timestamped samples are available for the selected areas."}), 404

    ranked = hourly.sort_values(
        ["high_congestion_percent", "average_speed_kmph"],
        ascending=[False, True],
    )
    peak = ranked.iloc[0]
    peak_hours = [
        {
            "hour": int(row.hour),
            "time": f"{int(row.hour):02d}:00-{(int(row.hour) + 1) % 24:02d}:00",
            "average_speed_kmph": round(float(row.average_speed_kmph), 1),
            "average_free_flow_speed_kmph": round(float(row.average_free_flow_speed_kmph), 1),
            "average_vehicle_count": round(float(row.average_vehicle_count)),
            "average_rainfall_mm": round(float(row.average_rainfall_mm), 2),
            "high_congestion_percent": round(float(row.high_congestion_percent), 1),
            "sample_count": int(row.sample_count),
        }
        for row in ranked.head(3).itertuples(index=False)
    ]
    chart_hours = [
        {
            "hour": int(row.hour),
            "average_speed_kmph": round(float(row.average_speed_kmph), 1),
            "average_free_flow_speed_kmph": round(float(row.average_free_flow_speed_kmph), 1),
            "average_vehicle_count": round(float(row.average_vehicle_count)),
            "average_rainfall_mm": round(float(row.average_rainfall_mm), 2),
            "high_congestion_percent": round(float(row.high_congestion_percent), 1),
        }
        for row in hourly.sort_values("hour").itertuples(index=False)
    ]
    return jsonify({
        "city": city,
        "areas": areas or ["all areas"],
        "peak_hour": int(peak["hour"]),
        "peak_time": f"{int(peak['hour']):02d}:00-{(int(peak['hour']) + 1) % 24:02d}:00",
        "peak_hours": peak_hours,
        "hourly": chart_hours,
        "note": "Estimate from historical synthetic demo samples; not a live forecast.",
    })


@app.get("/api/model-evaluation")
def model_evaluation():
    model_bundle = load_model()
    if model_bundle is None:
        return jsonify({"error": "Train the model first using: python train_model.py"}), 400

    selected_model = model_bundle["model"]
    return jsonify({
        "selected_model": model_bundle.get("model_name", "Selected model"),
        "classes": ["Low", "Medium", "High"],
        "split_info": model_bundle.get("split_info", {}),
        "cv_metrics": model_bundle.get("cv_metrics", model_bundle.get("model_metrics", {})),
        "test_metrics": model_bundle.get("test_metrics", {}),
        "confusion_matrix": model_bundle.get("confusion_matrix", {}),
        "classification_report": model_bundle.get("classification_report", {}),
        "probabilities_supported": bool(hasattr(selected_model, "predict_proba")),
        "note": (
            "Evaluation metrics are computed on the included synthetic demonstration dataset "
            "(not real-world traffic data). Cross-validation results on the training split are "
            "kept separate from the independent stratified 20% test-set evaluation."
        ),
    })


@app.post("/api/predict")
def predict():
    model_bundle = load_model()
    if model_bundle is None:
        return jsonify({"error": "Train the model first using: python train_model.py"}), 400
    body = request.get_json(silent=True) or {}
    try:
        raw_speed = float(body.get("speed", 20))
        raw_free = float(body.get("free_flow_speed", 50))
        raw_hour = int(body.get("hour", 9))
        raw_day = int(body.get("day_of_week", 1))
        raw_rain = float(body.get("rainfall_mm", 0))
        raw_vehicles = int(body.get("vehicle_count", 500))
        if not all(math.isfinite(v) for v in (raw_speed, raw_free, raw_rain)):
            raise ValueError("Non-finite numeric value")
        values = {
            "avg_speed_kmph": max(0.0, raw_speed),
            "free_flow_speed_kmph_reference": max(0.0, raw_free),
            "hour": min(23, max(0, raw_hour)),
            "day_of_week": min(6, max(0, raw_day)),
            "rainfall_mm_synthetic": max(0.0, raw_rain),
            "vehicle_count_estimated": max(0, raw_vehicles),
        }
    except (TypeError, ValueError):
        return jsonify({"error": "All prediction inputs must contain valid numeric values"}), 400

    features = pd.DataFrame([values], columns=model_bundle["features"])
    selected_model = model_bundle["model"]
    prediction = selected_model.predict(features)[0]

    probabilities_supported = bool(hasattr(selected_model, "predict_proba"))
    ordered_probabilities = None
    if probabilities_supported:
        raw_probs = selected_model.predict_proba(features)[0]
        prob_by_label = {
            str(model_bundle["classes"][int(class_id)]): round(float(probability), 3)
            for class_id, probability in zip(selected_model.classes_, raw_probs)
        }
        ordered_probabilities = {
            label: prob_by_label[label]
            for label in ("Low", "Medium", "High")
            if label in prob_by_label
        }

    model_predictions = {
        name: str(model_bundle["classes"][int(model.predict(features)[0])])
        for name, model in model_bundle.get(
            "models",
            {model_bundle.get("model_name", "Selected model"): selected_model},
        ).items()
    }
    df = load_data()
    historical_counts = {
        label: int((df["congestion_level"] == label).sum())
        for label in ("Low", "Medium", "High")
    }
    return jsonify({
        "predicted_congestion": str(model_bundle["classes"][int(prediction)]),
        "model_name": model_bundle.get("model_name", "Selected model"),
        "model_predictions": model_predictions,
        "model_metrics": model_bundle.get("cv_metrics", model_bundle.get("model_metrics", {})),
        "test_metrics": model_bundle.get("test_metrics", {}),
        "probabilities_supported": probabilities_supported,
        "probabilities": ordered_probabilities,
        "probabilities_note": "Class probabilities are model estimates, not guaranteed outcomes.",
        "historical_counts": historical_counts,
        "historical_sample_count": int(len(df)),
        "note": (
            "Demonstration prediction trained on synthetic data (not real-world traffic data), "
            "not a verified live forecast. Class probabilities are model estimates, not guaranteed outcomes."
        ),
    })


@app.post("/api/junction-count")
def junction_count():
    body = request.get_json(silent=True) or {}
    try:
        origin_lat = float(body["origin_lat"])
        origin_lon = float(body["origin_lon"])
        destination_lat = float(body["destination_lat"])
        destination_lon = float(body["destination_lon"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Choose a valid start and destination area."}), 400

    coordinates = (origin_lat, origin_lon, destination_lat, destination_lon)
    if not all(math.isfinite(value) for value in coordinates):
        return jsonify({"error": "Route coordinates must be finite numbers."}), 400
    if not (-90 <= origin_lat <= 90 and -90 <= destination_lat <= 90 and
            -180 <= origin_lon <= 180 and -180 <= destination_lon <= 180):
        return jsonify({"error": "Route coordinates are outside valid latitude/longitude ranges."}), 400
    if origin_lat == destination_lat and origin_lon == destination_lon:
        return jsonify({"error": "Choose different start and destination areas."}), 400

    locations = f"{origin_lon},{origin_lat};{destination_lon},{destination_lat}"
    try:
        response = requests.get(
            f"https://router.project-osrm.org/route/v1/driving/{locations}",
            params={"overview": "false", "steps": "true"},
            timeout=20,
        )
    except requests.RequestException:
        return jsonify({
            "error": "Could not connect to the routing service to estimate junctions."
        }), 502
    if not response.ok:
        return jsonify({
            "error": f"The routing service returned HTTP {response.status_code} while estimating junctions."
        }), 502
    try:
        payload = response.json()
    except ValueError:
        return jsonify({"error": "The routing service returned an unreadable response."}), 502

    route_items = payload.get("routes")
    if payload.get("code") != "Ok" or not isinstance(route_items, list) or not route_items:
        return jsonify({"error": "No road route was found between the selected areas."}), 502

    intersections = set()
    try:
        for leg in route_items[0].get("legs", []):
            for step in leg.get("steps", []):
                for intersection in step.get("intersections", []):
                    location = intersection.get("location", [])
                    if len(location) != 2:
                        continue
                    longitude, latitude = map(float, location)
                    near_endpoint = any(
                        math.hypot(
                            latitude - endpoint_lat,
                            (longitude - endpoint_lon) * math.cos(math.radians(endpoint_lat)),
                        ) < 0.00025
                        for endpoint_lat, endpoint_lon in (
                            (origin_lat, origin_lon),
                            (destination_lat, destination_lon),
                        )
                    )
                    if not near_endpoint:
                        intersections.add((round(latitude, 5), round(longitude, 5)))
    except (AttributeError, TypeError, ValueError):
        return jsonify({"error": "The routing service returned junction data in an unexpected format."}), 502

    return jsonify({
        "junction_count": len(intersections),
        "note": "Approximate mapped road intersections on one suggested path, not verified traffic-signal counts.",
    })


@app.get("/api/predict-all-cities")
def predict_selected_city():
    model_bundle = load_model()
    if model_bundle is None:
        return jsonify({"error": "Train the model first using: python train_model.py"}), 400

    df = load_data()
    city = request.args.get("city", "").strip()
    if not city:
        return jsonify({"error": "Select a city."}), 400
    if city not in df["city"].unique():
        return jsonify({"error": "Unknown city"}), 400

    df = df[df["city"] == city].copy()
    historical_counts = {
        label: int((df["congestion_level"] == label).sum())
        for label in ("Low", "Medium", "High")
    }
    historical_sample_count = int(len(df))
    area_high_counts = (
        df[df["congestion_level"] == "High"]
        .groupby("area")
        .size()
        .sort_values(ascending=False)
    )
    historical_high_areas = [
        {
            "area": str(area),
            "count": int(count),
        }
        for area, count in area_high_counts.head(5).items()
    ]
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    latest = (
        df.dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .groupby(["city", "area", "road_id"], as_index=False)
        .tail(1)
        .sort_values("area")
        .copy()
    )
    if latest.empty:
        return jsonify({"error": "No timestamped traffic samples are available."}), 404

    latest["hour"] = latest["timestamp"].dt.hour
    latest["day_of_week"] = latest["timestamp"].dt.dayofweek
    features = latest.reindex(columns=model_bundle["features"]).apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0)

    selected_model = model_bundle["model"]
    predictions = selected_model.predict(features)
    probabilities_supported = bool(hasattr(selected_model, "predict_proba"))
    probability_rows = (
        selected_model.predict_proba(features) if probabilities_supported else None
    )
    classes = model_bundle["classes"]
    model_classes = getattr(selected_model, "classes_", None)

    results = []
    for index, (_, row) in enumerate(latest.iterrows()):
        if probabilities_supported and probability_rows is not None and model_classes is not None:
            raw_probs = [float(probability) for probability in probability_rows[index]]
            confidence_percent = round(max(raw_probs) * 100, 2)
            prob_by_label = {
                str(classes[int(class_id)]): round(probability, 3)
                for class_id, probability in zip(model_classes, raw_probs)
            }
            probabilities = {
                label: prob_by_label[label]
                for label in ("Low", "Medium", "High")
                if label in prob_by_label
            }
        else:
            probabilities = None
            confidence_percent = None
        vehicle_count = int(row["vehicle_count_estimated"])
        present_congestion = str(row["congestion_level"])
        results.append({
            "city": str(row["city"]),
            "area": str(row["area"]),
            "road_id": str(row["road_id"]),
            "speed_kmph": round(float(row["avg_speed_kmph"]), 1),
            "vehicle_count": vehicle_count,
            "hour": int(row["hour"]),
            "predicted_congestion": str(classes[int(predictions[index])]),
            "present_congestion": present_congestion,
            "confidence_percent": confidence_percent,
            "probabilities": probabilities,
        })

    counts = {
        label: sum(row["predicted_congestion"] == label for row in results)
        for label in classes
    }
    present_counts = {
        label: sum(row["present_congestion"] == label for row in results)
        for label in ("Low", "Medium", "High")
    }
    return jsonify({
        "city": city,
        "city_count": 1,
        "area_count": len(results),
        "counts": counts,
        "present_counts": present_counts,
        "historical_counts": historical_counts,
        "historical_sample_count": historical_sample_count,
        "historical_high_areas": historical_high_areas,
        "areas": results,
        "note": "Estimates use the latest included synthetic samples; they are not live traffic forecasts.",
    })


@app.post("/api/assistant")
def traffic_assistant():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "Send a question and selected city."}), 400

    question = body.get("question")
    city = body.get("city", "Bengaluru")
    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "Enter a traffic question."}), 400
    question = question.strip()
    if len(question) > 500:
        return jsonify({"error": "Keep the question under 500 characters."}), 400
    if not isinstance(city, str) or not city.strip():
        return jsonify({"error": "Select a valid city."}), 400
    city = city.strip()

    df = load_data()
    model_bundle = load_model()
    context = body.get("context") if isinstance(body.get("context"), dict) else None
    origin_area = body.get("origin_area") if isinstance(body.get("origin_area"), str) else None
    destination_area = body.get("destination_area") if isinstance(body.get("destination_area"), str) else None

    result = assistant_engine.answer_question(
        question=question,
        df=df,
        model_bundle=model_bundle,
        ui_city=city if city in df["city"].unique() else None,
        origin_area=origin_area,
        destination_area=destination_area,
        context=context,
    )
    return jsonify(result)


@app.post("/api/simulate")
def simulate():
    body = request.get_json(silent=True) or {}
    try:
        vehicles = max(0, int(body.get("vehicle_count", 800)))
        diverted = min(50, max(0.0, float(body.get("diverted_percent", 15))))
        waiting = max(0.0, float(body.get("waiting_minutes", 12)))
    except (TypeError, ValueError):
        return jsonify({"error": "All scenario inputs must contain valid numeric values"}), 400
    remaining = round(vehicles * (1 - diverted / 100))
    after = round(waiting * remaining / vehicles, 1) if vehicles else 0
    reduction = round((waiting - after) / waiting * 100, 1) if waiting else 0
    return jsonify({
        "vehicles_before": vehicles,
        "vehicles_after_estimated": remaining,
        "waiting_before_minutes": waiting,
        "waiting_after_estimated_minutes": after,
        "estimated_wait_reduction_percent": reduction,
        "note": "Illustrative scenario estimate only; not calibrated traffic engineering.",
    })


@app.get("/api/routes/status")
def route_provider_status():
    api_key = os.getenv("TOMTOM_API_KEY")
    live_traffic_enabled = bool(api_key and api_key != "PASTE_YOUR_KEY_HERE")
    return jsonify({
        "live_traffic_enabled": live_traffic_enabled,
        "provider": "TomTom Routing API" if live_traffic_enabled else "OSRM",
        "message": (
            "Live-traffic routes are enabled."
            if live_traffic_enabled
            else "TomTom is not configured. Routes use OSRM without live traffic."
        ),
    })


@app.post("/api/traffic/live")
def live_route_traffic():
    api_key = os.getenv("TOMTOM_API_KEY")
    if not api_key or api_key == "PASTE_YOUR_KEY_HERE":
        return jsonify({"error": "TomTom live traffic is not configured."}), 503

    body = request.get_json(silent=True) or {}
    city = body.get("city")
    road_ids = body.get("road_ids")
    if not isinstance(city, str) or not isinstance(road_ids, list) or not road_ids:
        return jsonify({"error": "Select a city and at least one route area."}), 400
    if len(road_ids) > 2 or not all(isinstance(road_id, str) for road_id in road_ids):
        return jsonify({"error": "Request live traffic for one or two valid route areas."}), 400
    road_ids = list(dict.fromkeys(road_ids))

    areas = load_data()
    areas = areas.loc[
        (areas["city"] == city) & areas["road_id"].isin(road_ids),
        ["road_id", "latitude", "longitude"],
    ].drop_duplicates("road_id")
    if len(areas) != len(road_ids):
        return jsonify({"error": "The selected route areas were not found in this city."}), 400

    url = "https://api.tomtom.com/traffic/services/4/flowSegmentData/relative0/10/json"
    live_areas = {}
    for area in areas.to_dict("records"):
        try:
            response = requests.get(
                url,
                params={
                    "point": f"{area['latitude']},{area['longitude']}",
                    "unit": "KMPH",
                    "key": api_key,
                },
                timeout=10,
            )
        except requests.RequestException:
            return jsonify({
                "error": "Could not reach TomTom live traffic. The prediction is using the included area samples."
            }), 502
        if not response.ok:
            return jsonify({
                "error": (
                    "TomTom live traffic returned HTTP "
                    f"{response.status_code}. The prediction is using the included area samples."
                )
            }), 502
        try:
            segment = response.json()["flowSegmentData"]
            current_speed = float(segment["currentSpeed"])
            free_flow_speed = float(segment["freeFlowSpeed"])
        except (KeyError, TypeError, ValueError):
            return jsonify({
                "error": "TomTom returned incomplete live traffic data. The prediction is using the included area samples."
            }), 502
        if not math.isfinite(current_speed) or not math.isfinite(free_flow_speed):
            return jsonify({
                "error": "TomTom returned invalid live traffic speeds. The prediction is using the included area samples."
            }), 502
        live_areas[area["road_id"]] = {
            "current_speed_kmph": current_speed,
            "free_flow_speed_kmph_reference": free_flow_speed,
        }

    return jsonify({"areas": live_areas})


@app.get("/api/traffic/tiles/flow/<int:zoom>/<int:x>/<int:y>.png")
def tomtom_traffic_flow_tile(zoom, x, y):
    api_key = os.getenv("TOMTOM_API_KEY")
    if not api_key or api_key == "PASTE_YOUR_KEY_HERE":
        return jsonify({"error": "TomTom live traffic is not configured."}), 503
    if zoom < 0 or zoom > 22 or x >= 2 ** zoom or y >= 2 ** zoom:
        return jsonify({"error": "Traffic tile coordinates are out of range."}), 400

    url = f"https://api.tomtom.com/traffic/map/4/tile/flow/relative/{zoom}/{x}/{y}.png"
    try:
        response = requests.get(url, params={"key": api_key}, timeout=15)
    except requests.RequestException:
        return jsonify({"error": "Could not reach TomTom traffic tiles."}), 502
    if not response.ok or not response.headers.get("Content-Type", "").startswith("image/png"):
        return jsonify({"error": "TomTom did not return a traffic map tile."}), 502
    return Response(
        response.content,
        mimetype="image/png",
        headers={"Cache-Control": "public, max-age=60"},
    )


@app.post("/api/routes")
def alternative_routes():
    body = request.get_json(silent=True) or {}
    try:
        origin_lat = float(body["origin_lat"])
        origin_lon = float(body["origin_lon"])
        destination_lat = float(body["destination_lat"])
        destination_lon = float(body["destination_lon"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Choose a valid origin and destination."}), 400

    coordinates = (origin_lat, origin_lon, destination_lat, destination_lon)
    if not all(math.isfinite(value) for value in coordinates):
        return jsonify({"error": "Route coordinates must be finite numbers."}), 400
    if not (-90 <= origin_lat <= 90 and -90 <= destination_lat <= 90 and
            -180 <= origin_lon <= 180 and -180 <= destination_lon <= 180):
        return jsonify({"error": "Route coordinates are outside valid latitude/longitude ranges."}), 400
    if origin_lat == destination_lat and origin_lon == destination_lon:
        return jsonify({"error": "Choose different origin and destination areas."}), 400

    api_key = os.getenv("TOMTOM_API_KEY")
    if api_key and api_key != "PASTE_YOUR_KEY_HERE":
        locations = f"{origin_lat},{origin_lon}:{destination_lat},{destination_lon}"
        url = f"https://api.tomtom.com/routing/1/calculateRoute/{locations}/json"
        params = {
            "key": api_key,
            "routeType": "fastest",
            "traffic": "true",
            "maxAlternatives": 2,
        }
        source = "TomTom Routing API with live traffic"
        traffic_aware = True
    else:
        locations = f"{origin_lon},{origin_lat};{destination_lon},{destination_lat}"
        url = f"https://router.project-osrm.org/route/v1/driving/{locations}"
        params = {
            "alternatives": "2",
            "overview": "full",
            "geometries": "geojson",
            "steps": "true",
        }
        source = "OSRM public routing API (no live traffic)"
        traffic_aware = False

    try:
        response = requests.get(url, params=params, timeout=20)
    except requests.RequestException:
        return jsonify({
            "error": "Could not connect to the routing service. Check your internet connection and try again."
        }), 502
    if not response.ok:
        return jsonify({
            "error": f"The routing service returned HTTP {response.status_code}. Check the selected areas and try again."
        }), 502
    try:
        payload = response.json()
    except ValueError:
        return jsonify({"error": "The routing service returned an unreadable response."}), 502

    if traffic_aware:
        route_items = payload.get("routes")
    else:
        if payload.get("code") != "Ok":
            return jsonify({
                "error": "No route was found between those areas. Try different start and destination points."
            }), 502
        route_items = payload.get("routes")
    if not isinstance(route_items, list) or not route_items:
        return jsonify({"error": "The routing service did not return a route for those areas."}), 502

    routes = []
    for index, route in enumerate(route_items, start=1):
        try:
            if traffic_aware:
                summary = route["summary"]
                distance_km = float(summary["lengthInMeters"]) / 1000
                travel_minutes = float(summary["travelTimeInSeconds"]) / 60
                delay_minutes = float(summary.get("trafficDelayInSeconds", 0)) / 60
                geometry = [
                    [float(point["latitude"]), float(point["longitude"])]
                    for leg in route.get("legs", [])
                    for point in leg.get("points", [])
                ]
            else:
                distance_km = float(route["distance"]) / 1000
                travel_minutes = float(route["duration"]) / 60
                delay_minutes = None
                geometry = [
                    [float(latitude), float(longitude)]
                    for longitude, latitude in route.get("geometry", {}).get("coordinates", [])
                ]
        except (KeyError, TypeError, ValueError):
            return jsonify({
                "error": "The routing service returned route data in an unexpected format."
            }), 502
        routes.append({
            "name": "Suggested route" if index == 1 else f"Alternative {index - 1}",
            "distance_km": round(distance_km, 1),
            "travel_time_minutes": round(travel_minutes, 1),
            "traffic_delay_minutes": round(delay_minutes, 1) if delay_minutes is not None else None,
            "geometry": geometry,
        })

    return jsonify({
        "source": source,
        "note": "Route details are estimates and do not control traffic signals.",
        "routes": routes,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
