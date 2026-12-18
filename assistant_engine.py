from difflib import SequenceMatcher
import os
import re
from typing import Any, Callable

import pandas as pd

import gemini_assistant


DAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
DAY_ALIASES = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}

CITY_ALIASES = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "blr": "Bengaluru",
    "chennai": "Chennai",
    "madras": "Chennai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "pune": "Pune",
    "poona": "Pune",
}

AREA_ALIASES = {
    "orr": "Outer Ring Road",
    "ecity": "Electronic City",
    "e city": "Electronic City",
    "cp": "Connaught Place",
    "hitec": "HITEC City",
    "hi tech city": "HITEC City",
    "kp": "Koregaon Park",
    "weh": "Western Express Highway",
    "bkc": "Bandra",
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "can", "city",
    "cities", "compare", "comparison", "congestion", "current", "data", "day",
    "days", "do", "does", "during", "estimate", "estimated", "explain", "for",
    "forecast", "from", "give", "high", "highest", "hour", "hours", "how", "i",
    "in", "is", "it", "its", "latest", "level", "levels", "low", "lowest",
    "many", "max", "maximum", "me", "medium", "min", "minimum", "model",
    "morning", "most", "much", "now", "of", "on", "or", "overall", "peak",
    "please", "predict", "prediction", "rain", "rainfall", "rate", "record",
    "records", "road", "route", "rush", "sample", "samples", "show", "slow",
    "slowest", "speed", "speeds", "stats", "status", "tell", "than", "that",
    "the", "there", "this", "time", "to", "today", "total", "traffic", "trend",
    "use", "using", "vehicle", "vehicles", "vs", "versus", "what", "when",
    "where", "which", "with", "worst", "best", "weekend", "weekday", "weekdays",
    "weekends", "evening", "afternoon", "night", "history", "historical",
    "average", "avg", "mean", "count", "rank", "top", "bottom", "about", "all",
    "area", "areas", "if", "would", "will", "be", "drops", "drop", "rises",
    "increase", "decreases", "km", "kmph", "kmh", "mm", "am", "pm",
}

HIGH_CONFIDENCE_THRESHOLD = 0.79
MEDIUM_CONFIDENCE_THRESHOLD = 0.68
AMBIGUITY_MARGIN = 0.06


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.casefold())
    return re.sub(r"\s+", " ", cleaned).strip()


def build_catalog(df: pd.DataFrame) -> dict[str, Any]:
    cities = sorted(str(c) for c in df["city"].dropna().unique())
    city_by_norm = {_normalize_text(c): c for c in cities}
    for alias, target in CITY_ALIASES.items():
        if target in cities:
            city_by_norm[alias] = target

    area_records: list[dict[str, str]] = []
    areas_by_city: dict[str, list[str]] = {}
    cities_by_area: dict[str, list[str]] = {}
    for city, area in df[["city", "area"]].drop_duplicates().itertuples(index=False):
        c_str = str(city)
        a_str = str(area)
        areas_by_city.setdefault(c_str, []).append(a_str)
        cities_by_area.setdefault(a_str, []).append(c_str)
        area_records.append({
            "city": c_str,
            "area": a_str,
            "norm": _normalize_text(a_str),
        })

    area_by_norm: dict[str, list[dict[str, str]]] = {}
    for rec in area_records:
        area_by_norm.setdefault(rec["norm"], []).append(rec)
    for alias, target in AREA_ALIASES.items():
        for rec in area_records:
            if rec["area"] == target:
                area_by_norm.setdefault(alias, []).append(rec)

    return {
        "cities": cities,
        "city_by_norm": city_by_norm,
        "areas_by_city": areas_by_city,
        "cities_by_area": cities_by_area,
        "area_records": area_records,
        "area_by_norm": area_by_norm,
    }


def _live_traffic_configured() -> bool:
    api_key = os.getenv("TOMTOM_API_KEY")
    return bool(api_key and api_key != "PASTE_YOUR_KEY_HERE")


def _extract_ngrams(tokens: list[str], min_n: int = 1, max_n: int = 4) -> list[tuple[int, int, str]]:
    grams = []
    length = len(tokens)
    for size in range(min(max_n, length), min_n - 1, -1):
        for start in range(0, length - size + 1):
            phrase = " ".join(tokens[start : start + size])
            grams.append((start, start + size, phrase))
    return grams


def _fuzzy_area_candidates(
    phrase: str,
    catalog: dict[str, Any],
    preferred_city: str | None = None,
) -> list[tuple[float, dict[str, str]]]:
    scored: list[tuple[float, dict[str, str]]] = []
    seen: set[tuple[str, str]] = set()
    for rec in catalog["area_records"]:
        key = (rec["city"], rec["area"])
        if key in seen:
            continue
        seen.add(key)
        ratio = SequenceMatcher(None, phrase, rec["norm"]).ratio()
        if preferred_city and rec["city"] == preferred_city:
            ratio = min(1.0, ratio + 0.03)
        if ratio >= MEDIUM_CONFIDENCE_THRESHOLD:
            scored.append((ratio, rec))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored


def resolve_entities(
    question: str,
    catalog: dict[str, Any],
    ui_city: str | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    norm_q = _normalize_text(question)
    tokens = norm_q.split()
    used_indices: set[int] = set()

    # 0. Pre-match multi-word exact/alias areas (2-4 tokens) BEFORE cities so
    # areas containing city names (e.g. "Pune Station") are not split by city matching.
    mentioned_areas: list[dict[str, str]] = []
    area_corrections: list[str] = []
    ambiguous_areas: list[dict[str, str]] = []

    def _add_area(rec: dict[str, str]) -> None:
        if not any(a["city"] == rec["city"] and a["area"] == rec["area"] for a in mentioned_areas):
            mentioned_areas.append(rec)

    for start, end, phrase in _extract_ngrams(tokens, 2, 4):
        if any(i in used_indices for i in range(start, end)):
            continue
        if phrase in catalog["area_by_norm"]:
            matches = catalog["area_by_norm"][phrase]
            if len(matches) == 1:
                _add_area(matches[0])
                used_indices.update(range(start, end))
            else:
                ambiguous_areas.extend(matches)
                used_indices.update(range(start, end))

    # 1. Resolve explicit cities (longest n-gram first)
    mentioned_cities: list[str] = []
    city_corrections: list[str] = []
    ambiguous_cities: list[str] = []

    for start, end, phrase in _extract_ngrams(tokens, 1, 2):
        if any(i in used_indices for i in range(start, end)):
            continue
        if phrase in catalog["city_by_norm"]:
            city = catalog["city_by_norm"][phrase]
            if city not in mentioned_cities:
                mentioned_cities.append(city)
            used_indices.update(range(start, end))

    # Fuzzy city check on single non-stopword tokens if no exact city matched
    for idx, tok in enumerate(tokens):
        if idx in used_indices or tok in STOPWORDS or len(tok) < 4:
            continue
        best_city = None
        best_score = 0.0
        second_score = 0.0
        for c_norm, c_name in catalog["city_by_norm"].items():
            if " " in c_norm:
                continue
            score = SequenceMatcher(None, tok, c_norm).ratio()
            if score > best_score:
                if best_city != c_name:
                    second_score = best_score
                best_score = score
                best_city = c_name
            elif score > second_score and c_name != best_city:
                second_score = score
        if best_city and best_score >= HIGH_CONFIDENCE_THRESHOLD and (best_score - second_score) >= AMBIGUITY_MARGIN:
            if best_city not in mentioned_cities:
                mentioned_cities.append(best_city)
                if best_score < 1.0:
                    city_corrections.append(f"Interpreted '{tok}' as {best_city}")
            used_indices.add(idx)
        elif best_city and MEDIUM_CONFIDENCE_THRESHOLD <= best_score < HIGH_CONFIDENCE_THRESHOLD:
            if best_city not in ambiguous_cities:
                ambiguous_cities.append(best_city)

    preferred_city = mentioned_cities[0] if mentioned_cities else None

    # 2. Resolve remaining areas (1-token exact/alias)
    for start, end, phrase in _extract_ngrams(tokens, 1, 1):
        if any(i in used_indices for i in range(start, end)):
            continue
        if phrase in catalog["area_by_norm"]:
            matches = catalog["area_by_norm"][phrase]
            if preferred_city:
                city_matches = [m for m in matches if m["city"] == preferred_city]
                if city_matches:
                    matches = city_matches
            if len(matches) == 1:
                _add_area(matches[0])
                used_indices.update(range(start, end))
            else:
                ambiguous_areas.extend(matches)
                used_indices.update(range(start, end))

    # Fuzzy area matching for remaining informative phrases
    for start, end, phrase in _extract_ngrams(tokens, 1, 3):
        if any(i in used_indices for i in range(start, end)):
            continue
        phrase_tokens = phrase.split()
        if all(t in STOPWORDS or t.isdigit() for t in phrase_tokens):
            continue
        if phrase_tokens[0] in STOPWORDS or phrase_tokens[-1] in STOPWORDS:
            continue
        if len(phrase) < 4:
            continue
        # Skip single generic words like 'phase', 'road', 'city'
        if len(phrase_tokens) == 1 and phrase in {"phase", "nagar", "hills", "park", "station", "gate"}:
            continue

        candidates = _fuzzy_area_candidates(phrase, catalog, preferred_city=preferred_city)
        if not candidates:
            continue
        top_score, top_rec = candidates[0]
        # Check if multiple distinct areas are very close in score
        close_matches = [
            rec for score, rec in candidates
            if (top_score - score) < AMBIGUITY_MARGIN
        ]
        # Deduplicate close_matches by (city, area)
        unique_close = []
        for rec in close_matches:
            if not any(u["city"] == rec["city"] and u["area"] == rec["area"] for u in unique_close):
                unique_close.append(rec)

        if top_score >= HIGH_CONFIDENCE_THRESHOLD and len(unique_close) == 1:
            _add_area(top_rec)
            if top_score < 1.0:
                area_corrections.append(f"Matched '{phrase}' to {top_rec['area']} ({top_rec['city']})")
            used_indices.update(range(start, end))
        elif len(unique_close) > 1 or MEDIUM_CONFIDENCE_THRESHOLD <= top_score < HIGH_CONFIDENCE_THRESHOLD:
            for rec in unique_close[:4]:
                if not any(a["city"] == rec["city"] and a["area"] == rec["area"] for a in ambiguous_areas):
                    ambiguous_areas.append(rec)
            used_indices.update(range(start, end))

    # 3. Determine effective city (explicit city or area's city overrides UI city)
    effective_cities = list(mentioned_cities)
    for area_rec in mentioned_areas:
        if area_rec["city"] not in effective_cities:
            effective_cities.append(area_rec["city"])

    is_all_cities_query = bool(
        re.search(r"\b(all cities|across cities|every city|which city|compare cities|six cities|6 cities)\b", norm_q)
    )

    used_context = False
    is_contextual_prediction = bool(
        re.search(r"\b(predict|prediction|forecast|what if|if speed|if rainfall|if vehicle)\b", norm_q)
    )
    if not effective_cities and not is_all_cities_query and context:
        if (_is_followup_question(norm_q) or is_contextual_prediction) and context.get("last_city"):
            effective_cities = [context["last_city"]]
            if not mentioned_areas and context.get("last_areas") and not _mentions_city_wide(norm_q):
                for a in context["last_areas"]:
                    _add_area(a)
            used_context = True

    if not effective_cities and not is_all_cities_query and ui_city and ui_city in catalog["cities"]:
        effective_cities = [ui_city]

    return {
        "norm_q": norm_q,
        "mentioned_cities": mentioned_cities,
        "effective_cities": effective_cities,
        "mentioned_areas": mentioned_areas,
        "ambiguous_areas": ambiguous_areas,
        "ambiguous_cities": ambiguous_cities,
        "corrections": city_corrections + area_corrections,
        "is_all_cities_query": is_all_cities_query,
        "used_context": used_context,
    }


def _mentions_city_wide(norm_q: str) -> bool:
    return bool(re.search(r"\b(city|entire city|whole city|all areas|across areas)\b", norm_q))


def _is_followup_question(norm_q: str) -> bool:
    return bool(
        re.search(
            r"\b(there|that area|same area|it|those|them|what about|how about|and for|instead|also|compare with)\b",
            norm_q,
        )
    )


def extract_time_scope(norm_q: str) -> dict[str, Any]:
    explicit_latest = bool(re.search(r"\b(latest|current|currently|right now|most recent|present)\b", norm_q))
    explicit_historical = bool(
        re.search(
            r"\b(historical|history|30 day|30 days|all records|overall|all time|trend|pattern|patterns|across days)\b",
            norm_q,
        )
    )

    hour_val: int | None = None
    m_ampm = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", norm_q)
    if m_ampm:
        h = int(m_ampm.group(1))
        meridiem = m_ampm.group(3)
        if meridiem == "pm" and h < 12:
            h += 12
        elif meridiem == "am" and h == 12:
            h = 0
        if 0 <= h <= 23:
            hour_val = h
    else:
        m_24 = re.search(r"\b(?:at|hour)\s*(\d{1,2})(?::\d{2})?\b", norm_q)
        if m_24:
            h = int(m_24.group(1))
            if 0 <= h <= 23:
                hour_val = h

    time_window: tuple[str, list[int]] | None = None
    if hour_val is None:
        if re.search(r"\bmorning\b", norm_q):
            time_window = ("morning (06:00-11:59)", list(range(6, 12)))
        elif re.search(r"\bafternoon\b", norm_q):
            time_window = ("afternoon (12:00-16:59)", list(range(12, 17)))
        elif re.search(r"\bevening\b", norm_q):
            time_window = ("evening (17:00-21:59)", list(range(17, 22)))
        elif re.search(r"\bnight\b", norm_q):
            time_window = ("night (22:00-05:59)", [22, 23, 0, 1, 2, 3, 4, 5])

    day_filter: tuple[str, list[int]] | None = None
    if re.search(r"\bweekends?\b", norm_q):
        day_filter = ("weekend (Sat-Sun)", [5, 6])
    elif re.search(r"\bweekdays?\b", norm_q):
        day_filter = ("weekday (Mon-Fri)", [0, 1, 2, 3, 4])
    else:
        for alias, idx in DAY_ALIASES.items():
            if re.search(rf"\b{alias}\b", norm_q):
                day_filter = (DAY_NAMES[idx], [idx])
                break

    has_temporal_filter = hour_val is not None or time_window is not None or day_filter is not None
    use_historical = explicit_historical or has_temporal_filter or (
        not explicit_latest
        and bool(re.search(r"\b(average|avg|mean|peak|rush|busiest hour|maximum|max|minimum|min|total|sum)\b", norm_q))
    )

    return {
        "use_historical": use_historical,
        "explicit_latest": explicit_latest,
        "hour": hour_val,
        "time_window": time_window,
        "day_filter": day_filter,
    }


def extract_prediction_inputs(
    question: str,
    norm_q: str,
    time_scope: dict[str, Any],
) -> dict[str, float | int]:
    extracted: dict[str, float | int] = {}

    # Speed (avg_speed_kmph) vs free-flow speed
    m_free = re.search(r"free[\s\-]*flow(?:\s*speed)?\s*(?:is|of|=|:|to)?\s*(\d+(?:\.\d+)?)", norm_q)
    if m_free:
        extracted["free_flow_speed_kmph_reference"] = max(0.0, float(m_free.group(1)))

    q_without_free = re.sub(
        r"free[\s\-]*flow(?:\s*speed)?\s*(?:is|of|=|:|to)?\s*\d+(?:\.\d+)?(?:\s*km/?h|\s*kmph)?",
        " ",
        norm_q,
    )
    m_speed = re.search(
        r"(?:avg|average|current)?\s*speed\s*(?:is|of|=|:|to|drops to|at)?\s*(\d+(?:\.\d+)?)",
        q_without_free,
    ) or re.search(r"(\d+(?:\.\d+)?)\s*(?:km/?h|kmph)", q_without_free)
    if m_speed:
        extracted["avg_speed_kmph"] = max(0.0, float(m_speed.group(1)))

    m_veh = re.search(
        r"(?:vehicle\s*count|vehicles)\s*(?:is|of|=|:|to)?\s*(\d+)|(\d+)\s*vehicles?",
        norm_q,
    )
    if m_veh:
        val = m_veh.group(1) or m_veh.group(2)
        extracted["vehicle_count_estimated"] = max(0, int(val))

    m_rain = re.search(
        r"(?:rainfall|rain)\s*(?:is|of|=|:|to)?\s*(\d+(?:\.\d+)?)(?:\s*mm)?|(\d+(?:\.\d+)?)\s*mm\s*(?:of\s*)?(?:rain|rainfall)",
        norm_q,
    )
    if m_rain:
        val = m_rain.group(1) or m_rain.group(2)
        extracted["rainfall_mm_synthetic"] = max(0.0, float(val))

    if time_scope["hour"] is not None:
        extracted["hour"] = time_scope["hour"]
    if time_scope["day_filter"] is not None and len(time_scope["day_filter"][1]) == 1:
        extracted["day_of_week"] = time_scope["day_filter"][1][0]

    return extracted


def _detect_intent(
    norm_q: str,
    entities: dict[str, Any],
    extracted_features: dict[str, Any],
    context: dict[str, Any] | None,
) -> str:
    if re.fullmatch(r"(hi|hello|hey|help|good morning|good afternoon|good evening)", norm_q):
        return "greeting"

    # General traffic concepts or project/algorithm questions (no specific city/area data request)
    is_project_or_concept = bool(
        re.search(
            r"\b(what is|explain|how does|how do|why does|algorithm|algorithms|random forest|logistic regression|decision tree|spearman|confusion matrix|balanced accuracy|f1|precision|recall|stratified|free flow|causation|correlation|diversion|model evaluation)\b",
            norm_q,
        )
    )
    if is_project_or_concept and not entities["mentioned_areas"] and not entities["mentioned_cities"] and not extracted_features:
        return "general_knowledge"

    if re.search(r"\b(predict|prediction|forecast|what if|if speed|if rainfall|if vehicle|classify|probability|probabilities)\b", norm_q) or len(extracted_features) >= 2:
        return "prediction"

    if len(entities["mentioned_areas"]) >= 2 or len(entities["mentioned_cities"]) >= 2 or (
        re.search(r"\b(compare|comparison|versus|vs|difference between)\b", norm_q)
        and (entities["mentioned_areas"] or (context and context.get("last_areas")))
    ):
        return "comparison"

    if context and context.get("last_intent") == "prediction" and _is_followup_question(norm_q) and extracted_features:
        return "prediction"

    return "analytics"


def _handle_general_knowledge(norm_q: str, model_bundle: dict[str, Any] | None) -> dict[str, Any]:
    lines: list[str] = []
    if any(k in norm_q for k in ("algorithm", "random forest", "logistic regression", "decision tree", "model", "evaluation", "confusion matrix", "balanced accuracy", "precision", "recall", "f1", "stratified")):
        lines.append("Project ML & Evaluation Explanation (General / Project Knowledge):")
        lines.append(
            "- The project compares three scikit-learn classifiers: Random Forest, Decision Tree, and Logistic Regression (inside a StandardScaler pipeline)."
        )
        if model_bundle:
            selected = model_bundle.get("model_name", "Unknown")
            test_m = model_bundle.get("test_metrics", {}).get(selected, {})
            acc_str = f"{test_m['accuracy']*100:.2f}%" if "accuracy" in test_m else "N/A"
            bal_str = f"{test_m['balanced_accuracy']*100:.2f}%" if "balanced_accuracy" in test_m else "N/A"
            lines.append(
                f"- Currently selected model: {selected} (independent 20% stratified test accuracy: {acc_str}, balanced accuracy: {bal_str})."
            )
        lines.append(
            "- Balanced accuracy averages recall across Low, Medium, and High classes so imbalanced class counts do not hide minority-class errors."
        )
        lines.append(
            "- Confusion matrices compare actual vs. predicted classes on the held-out test set, while precision, recall, and F1-score measure per-class reliability."
        )
    elif "spearman" in norm_q or "correlation" in norm_q or "causation" in norm_q:
        lines.append("Statistical Feature Analysis Explanation (General Knowledge):")
        lines.append(
            "- Spearman rank correlation measures monotonic association between a numeric feature (like average speed or vehicle count) and ordinal congestion levels."
        )
        lines.append(
            "- Correlation and Random Forest feature importance identify statistical associations in the synthetic dataset; they do not prove causation."
        )
    elif "free flow" in norm_q or "free-flow" in norm_q:
        lines.append("Traffic Engineering Concept (General Knowledge):")
        lines.append(
            "- Free-flow speed is the reference speed vehicles travel along a road under light traffic with minimal delay or signal interference."
        )
        lines.append(
            "- Comparing current average speed against free-flow speed indicates congestion severity: larger speed drops generally correspond to heavier congestion."
        )
    elif "diversion" in norm_q or "manage" in norm_q or "reduce congestion" in norm_q:
        lines.append("Traffic Management Concept (General Knowledge):")
        lines.append(
            "- Traffic congestion occurs when vehicle demand approaches or exceeds road capacity, or when incidents/weather reduce effective speed."
        )
        lines.append(
            "- Common mitigation strategies include route diversion to alternate corridors, signal timing optimization, and peak-hour demand spreading."
        )
    else:
        lines.append("General Traffic & System Knowledge:")
        lines.append(
            "- Traffic congestion is typically evaluated using vehicle volume, average travel speed relative to free-flow speed, time-of-day demand peaks, and weather conditions."
        )
        lines.append(
            "- In this project, you can ask for synthetic dataset analytics across 6 cities (90 areas), multi-area comparisons, or ML congestion predictions."
        )

    lines.append("Note: This is a general/project explanation, not a live or dataset measurement.")
    return {
        "answer": "\n".join(lines),
        "source_type": "General / Project Knowledge",
        "fields_used": [],
        "clarification_needed": False,
    }


def _handle_prediction(
    entities: dict[str, Any],
    extracted_features: dict[str, float | int],
    df: pd.DataFrame,
    model_bundle: dict[str, Any] | None,
    context: dict[str, Any] | None,
) -> dict[str, Any]:
    if model_bundle is None:
        return {
            "answer": "The trained ML model is unavailable. Run `python train_model.py` first.",
            "source_type": "ML Model Error",
            "fields_used": [],
            "clarification_needed": False,
        }

    # Determine reference sample for auto-populating unspecified features
    ref_row = None
    ref_label = "default baseline"
    df_timed = df.copy()
    df_timed["timestamp"] = pd.to_datetime(df_timed["timestamp"], errors="coerce")
    df_timed = df_timed.dropna(subset=["timestamp"])

    if entities["mentioned_areas"]:
        area_rec = entities["mentioned_areas"][0]
        sub = df_timed[(df_timed["city"] == area_rec["city"]) & (df_timed["area"] == area_rec["area"])]
        if not sub.empty:
            ref_row = sub.sort_values("timestamp").iloc[-1]
            ref_label = f"latest synthetic sample for {area_rec['area']}, {area_rec['city']}"
    elif entities["effective_cities"]:
        city = entities["effective_cities"][0]
        sub = df_timed[df_timed["city"] == city]
        if not sub.empty:
            latest_city = sub.sort_values("timestamp").groupby(["area", "road_id"], as_index=False).tail(1)
            ref_row = latest_city.mean(numeric_only=True)
            ref_label = f"latest synthetic average across {city}"

    defaults = {
        "avg_speed_kmph": 25.0,
        "free_flow_speed_kmph_reference": 50.0,
        "hour": 9,
        "day_of_week": 1,
        "rainfall_mm_synthetic": 0.0,
        "vehicle_count_estimated": 400,
    }
    if context and context.get("last_prediction_inputs") and entities.get("used_context"):
        defaults.update(context["last_prediction_inputs"])
    elif ref_row is not None:
        for feat in model_bundle["features"]:
            if feat in ref_row and pd.notna(ref_row[feat]):
                val = float(ref_row[feat])
                defaults[feat] = int(round(val)) if feat in {"hour", "day_of_week", "vehicle_count_estimated"} else round(val, 2)

    final_inputs: dict[str, float | int] = {}
    feature_sources: list[str] = []
    for feat in model_bundle["features"]:
        if feat in extracted_features:
            final_inputs[feat] = extracted_features[feat]
            feature_sources.append(f"- {feat}: {final_inputs[feat]} (user-provided)")
        else:
            final_inputs[feat] = defaults[feat]
            feature_sources.append(f"- {feat}: {final_inputs[feat]} (auto-populated from {ref_label})")

    features_df = pd.DataFrame([final_inputs], columns=model_bundle["features"])
    selected_model = model_bundle["model"]
    selected_name = model_bundle.get("model_name", "Selected model")
    pred_idx = int(selected_model.predict(features_df)[0])
    pred_class = str(model_bundle["classes"][pred_idx])

    lines = [
        f"ML Congestion Prediction ({selected_name}): {pred_class}",
        "",
        "Model input features used:",
        *feature_sources,
    ]

    if hasattr(selected_model, "predict_proba"):
        raw_probs = selected_model.predict_proba(features_df)[0]
        prob_by_label = {
            str(model_bundle["classes"][int(cid)]): float(prob)
            for cid, prob in zip(selected_model.classes_, raw_probs)
        }
        ordered = [f"{lbl}: {prob_by_label.get(lbl, 0.0) * 100:.1f}%" for lbl in ("Low", "Medium", "High")]
        lines.append("")
        lines.append("Class probabilities (model estimates, not guaranteed outcomes): " + " · ".join(ordered))
    else:
        lines.append("")
        lines.append("Class probabilities: Not supported by the selected model.")

    lines.append("")
    lines.append(
        "Note: This is an ML model estimate trained on synthetic demonstration data, not a historical measurement or live forecast."
    )
    return {
        "answer": "\n".join(lines),
        "source_type": "ML Model Estimate (Synthetic Training Data)",
        "fields_used": list(model_bundle["features"]),
        "clarification_needed": False,
        "prediction_inputs": final_inputs,
    }


def _summarize_group(frame: pd.DataFrame) -> dict[str, Any]:
    counts = frame["congestion_level"].value_counts().to_dict()
    total = len(frame)
    return {
        "count": int(total),
        "avg_speed": round(float(frame["avg_speed_kmph"].mean()), 1),
        "min_speed": round(float(frame["avg_speed_kmph"].min()), 1),
        "max_speed": round(float(frame["avg_speed_kmph"].max()), 1),
        "avg_free_flow": round(float(frame["free_flow_speed_kmph_reference"].mean()), 1),
        "avg_vehicles": int(round(float(frame["vehicle_count_estimated"].mean()))),
        "max_vehicles": int(frame["vehicle_count_estimated"].max()),
        "min_vehicles": int(frame["vehicle_count_estimated"].min()),
        "total_vehicles": int(frame["vehicle_count_estimated"].sum()),
        "avg_rain": round(float(frame["rainfall_mm_synthetic"].mean()), 2),
        "low": int(counts.get("Low", 0)),
        "medium": int(counts.get("Medium", 0)),
        "high": int(counts.get("High", 0)),
        "high_pct": round(float(counts.get("High", 0) / total * 100), 1) if total else 0.0,
    }


def _handle_comparison(
    entities: dict[str, Any],
    time_scope: dict[str, Any],
    df: pd.DataFrame,
) -> dict[str, Any]:
    df_timed = df.copy()
    df_timed["timestamp"] = pd.to_datetime(df_timed["timestamp"], errors="coerce")
    df_timed = df_timed.dropna(subset=["timestamp"])

    if time_scope["hour"] is not None:
        df_timed = df_timed[df_timed["hour"] == time_scope["hour"]]
    elif time_scope["time_window"] is not None:
        df_timed = df_timed[df_timed["hour"].isin(time_scope["time_window"][1])]
    if time_scope["day_filter"] is not None:
        df_timed = df_timed[df_timed["day_of_week"].isin(time_scope["day_filter"][1])]

    scope_label = "full 30-day historical dataset" if time_scope["use_historical"] else "latest snapshot"
    if not time_scope["use_historical"]:
        df_scope = df_timed.sort_values("timestamp").groupby(["city", "area", "road_id"], as_index=False).tail(1)
    else:
        df_scope = df_timed

    targets: list[tuple[str, pd.DataFrame]] = []
    if len(entities["mentioned_areas"]) >= 2:
        for rec in entities["mentioned_areas"]:
            sub = df_scope[(df_scope["city"] == rec["city"]) & (df_scope["area"] == rec["area"])]
            targets.append((f"{rec['area']} ({rec['city']})", sub))
    elif len(entities["mentioned_cities"]) >= 2:
        for city in entities["mentioned_cities"]:
            sub = df_scope[df_scope["city"] == city]
            targets.append((city, sub))
    else:
        return {
            "answer": "Please specify at least two areas or two cities to compare (for example: 'Compare Whitefield and Hebbal' or 'Compare Bengaluru and Mumbai').",
            "source_type": "Clarification Needed",
            "fields_used": [],
            "clarification_needed": True,
        }

    summaries = [(name, _summarize_group(sub)) for name, sub in targets if not sub.empty]
    if len(summaries) < 2:
        return {
            "answer": "Not enough matching synthetic records were found for the requested comparison and time filter.",
            "source_type": "Synthetic Demonstration Data",
            "fields_used": ["city", "area", "timestamp"],
            "clarification_needed": False,
        }

    lines = [f"Comparison based on {scope_label} (synthetic demonstration data):"]
    for name, s in summaries:
        lines.append(
            f"- {name}: avg speed {s['avg_speed']} km/h (free-flow {s['avg_free_flow']} km/h), "
            f"avg vehicles {s['avg_vehicles']:,}, High congestion {s['high_pct']}% "
            f"({s['high']} High / {s['medium']} Medium / {s['low']} Low across {s['count']} records)."
        )

    slowest = min(summaries, key=lambda x: x[1]["avg_speed"])
    busiest = max(summaries, key=lambda x: x[1]["avg_vehicles"])
    lines.append(f"Summary: {slowest[0]} has the lowest average speed ({slowest[1]['avg_speed']} km/h), and {busiest[0]} has the highest average vehicle count ({busiest[1]['avg_vehicles']:,}).")
    lines.append("Source fields: city, area, avg_speed_kmph, free_flow_speed_kmph_reference, vehicle_count_estimated, congestion_level, timestamp.")
    return {
        "answer": "\n".join(lines),
        "source_type": "Synthetic Demonstration Data",
        "fields_used": ["city", "area", "avg_speed_kmph", "free_flow_speed_kmph_reference", "vehicle_count_estimated", "congestion_level", "timestamp"],
        "clarification_needed": False,
    }


def _handle_analytics(
    norm_q: str,
    entities: dict[str, Any],
    time_scope: dict[str, Any],
    df: pd.DataFrame,
) -> dict[str, Any]:
    df_timed = df.copy()
    df_timed["timestamp"] = pd.to_datetime(df_timed["timestamp"], errors="coerce")
    df_timed = df_timed.dropna(subset=["timestamp"])

    if entities["mentioned_areas"]:
        mask = pd.Series(False, index=df_timed.index)
        for rec in entities["mentioned_areas"]:
            mask = mask | ((df_timed["city"] == rec["city"]) & (df_timed["area"] == rec["area"]))
        subset = df_timed[mask].copy()
        geo_label = ", ".join(f"{r['area']} ({r['city']})" for r in entities["mentioned_areas"])
    elif entities["is_all_cities_query"]:
        subset = df_timed.copy()
        geo_label = "all 6 cities"
    elif entities["effective_cities"]:
        subset = df_timed[df_timed["city"].isin(entities["effective_cities"])].copy()
        geo_label = ", ".join(entities["effective_cities"])
    else:
        subset = df_timed.copy()
        geo_label = "all 6 cities"

    filter_notes: list[str] = []
    if time_scope["hour"] is not None:
        subset = subset[subset["hour"] == time_scope["hour"]]
        filter_notes.append(f"hour {time_scope['hour']:02d}:00")
    elif time_scope["time_window"] is not None:
        label, hours = time_scope["time_window"]
        subset = subset[subset["hour"].isin(hours)]
        filter_notes.append(label)
    if time_scope["day_filter"] is not None:
        label, days = time_scope["day_filter"]
        subset = subset[subset["day_of_week"].isin(days)]
        filter_notes.append(label)

    if subset.empty:
        return {
            "answer": f"No synthetic records matched {geo_label}" + (f" for {', '.join(filter_notes)}" if filter_notes else "") + ".",
            "source_type": "Synthetic Demonstration Data",
            "fields_used": ["city", "area", "timestamp"],
            "clarification_needed": False,
        }

    is_historical = time_scope["use_historical"]
    if not is_historical:
        working = subset.sort_values("timestamp").groupby(["city", "area", "road_id"], as_index=False).tail(1)
        scope_label = "latest snapshot"
    else:
        working = subset
        scope_label = "full 30-day historical period (2026-01-01 to 2026-01-30)"

    if filter_notes:
        scope_label += f" filtered to {', '.join(filter_notes)}"

    fields_used = ["city", "area", "timestamp", "avg_speed_kmph", "vehicle_count_estimated", "congestion_level"]

    # Peak hours / time-of-day pattern
    if re.search(r"\b(peak|rush|busiest hour|worst hour|best hour|hourly|time pattern)\b", norm_q):
        hourly = (
            subset.groupby("hour")
            .agg(
                high_pct=("congestion_level", lambda s: float((s == "High").mean() * 100)),
                avg_speed=("avg_speed_kmph", "mean"),
                avg_vehicles=("vehicle_count_estimated", "mean"),
            )
            .sort_values(["high_pct", "avg_speed"], ascending=[False, True])
        )
        top3 = [
            f"{int(h):02d}:00 ({row.high_pct:.1f}% High, {row.avg_speed:.1f} km/h, {int(round(row.avg_vehicles))} vehicles)"
            for h, row in hourly.head(3).iterrows()
        ]
        quietest_h, quiet_row = hourly.index[-1], hourly.iloc[-1]
        lines = [
            f"Hourly traffic pattern for {geo_label} ({scope_label}, {len(subset):,} synthetic records):",
            "- Top peak congestion hours: " + "; ".join(top3),
            f"- Least congested hour: {int(quietest_h):02d}:00 ({quiet_row.high_pct:.1f}% High, {quiet_row.avg_speed:.1f} km/h).",
            "Source fields: hour, congestion_level, avg_speed_kmph, vehicle_count_estimated, timestamp. (Synthetic demonstration data, not live traffic.)",
        ]
        return {"answer": "\n".join(lines), "source_type": "Synthetic Demonstration Data", "fields_used": fields_used + ["hour"], "clarification_needed": False}

    # Day-of-week pattern
    if re.search(r"\b(day of week|which day|busiest day|weekend vs weekday|daily pattern)\b", norm_q):
        daily = (
            subset.groupby("day_of_week")
            .agg(
                high_pct=("congestion_level", lambda s: float((s == "High").mean() * 100)),
                avg_speed=("avg_speed_kmph", "mean"),
                avg_vehicles=("vehicle_count_estimated", "mean"),
            )
            .sort_values(["high_pct", "avg_speed"], ascending=[False, True])
        )
        day_lines = [
            f"{DAY_NAMES[int(d)]}: {row.high_pct:.1f}% High, {row.avg_speed:.1f} km/h, {int(round(row.avg_vehicles))} avg vehicles"
            for d, row in daily.iterrows()
        ]
        lines = [
            f"Day-of-week pattern for {geo_label} (full 30-day historical dataset, {len(subset):,} synthetic records):",
            *[f"- {dl}" for dl in day_lines],
            "Source fields: day_of_week, congestion_level, avg_speed_kmph, vehicle_count_estimated. (Synthetic demonstration data.)",
        ]
        return {"answer": "\n".join(lines), "source_type": "Synthetic Demonstration Data", "fields_used": fields_used + ["day_of_week"], "clarification_needed": False}

    # City-wide ranking across all 6 cities
    if entities["is_all_cities_query"]:
        grouped = (
            working.groupby("city")
            .agg(
                avg_speed=("avg_speed_kmph", "mean"),
                avg_vehicles=("vehicle_count_estimated", "mean"),
                high_pct=("congestion_level", lambda s: float((s == "High").mean() * 100)),
                records=("congestion_level", "size"),
            )
            .sort_values(["high_pct", "avg_speed"], ascending=[False, True])
        )
        lines = [f"Cross-city summary ({scope_label}, synthetic demonstration data):"]
        for c, row in grouped.iterrows():
            lines.append(
                f"- {c}: {row.high_pct:.1f}% High congestion, avg speed {row.avg_speed:.1f} km/h, "
                f"avg vehicles {int(round(row.avg_vehicles)):,} ({int(row.records):,} records)."
            )
        lines.append("Source fields: city, congestion_level, avg_speed_kmph, vehicle_count_estimated, timestamp.")
        return {"answer": "\n".join(lines), "source_type": "Synthetic Demonstration Data", "fields_used": fields_used, "clarification_needed": False}

    # Area rankings (slowest, fastest, busiest, highest/lowest congestion, top N)
    m_top = re.search(r"\b(?:top|bottom)\s*(\d+)\b", norm_q)
    top_n = min(15, max(1, int(m_top.group(1)))) if m_top else 3
    if not entities["mentioned_areas"] and re.search(
        r"\b(slowest|fastest|busiest|most congested|least congested|highest congestion|lowest congestion|high congestion areas|low congestion areas|top|rank|ranking|worst|best)\b",
        norm_q,
    ):
        area_stats = (
            working.groupby("area")
            .agg(
                avg_speed=("avg_speed_kmph", "mean"),
                avg_vehicles=("vehicle_count_estimated", "mean"),
                high_pct=("congestion_level", lambda s: float((s == "High").mean() * 100)),
                low_pct=("congestion_level", lambda s: float((s == "Low").mean() * 100)),
                latest_level=("congestion_level", "last"),
            )
        )
        if re.search(r"\b(fastest|least congested|lowest congestion|low congestion|best)\b", norm_q):
            ranked = area_stats.sort_values(["low_pct", "avg_speed"], ascending=[False, False])
            title = f"Least congested / fastest areas in {geo_label}"
        elif re.search(r"\b(busiest|most vehicles|vehicle count)\b", norm_q):
            ranked = area_stats.sort_values("avg_vehicles", ascending=False)
            title = f"Busiest areas by vehicle count in {geo_label}"
        elif re.search(r"\b(slowest|lowest speed)\b", norm_q):
            ranked = area_stats.sort_values("avg_speed", ascending=True)
            title = f"Slowest areas in {geo_label}"
        else:
            ranked = area_stats.sort_values(["high_pct", "avg_speed"], ascending=[False, True])
            title = f"Most congested areas in {geo_label}"

        lines = [f"{title} ({scope_label}, synthetic demonstration data):"]
        for area_name, row in ranked.head(top_n).iterrows():
            lines.append(
                f"- {area_name}: avg speed {row.avg_speed:.1f} km/h, avg vehicles {int(round(row.avg_vehicles)):,}, "
                f"{row.high_pct:.1f}% High / {row.low_pct:.1f}% Low."
            )
        lines.append("Source fields: city, area, avg_speed_kmph, vehicle_count_estimated, congestion_level, timestamp.")
        return {"answer": "\n".join(lines), "source_type": "Synthetic Demonstration Data", "fields_used": fields_used, "clarification_needed": False}

    # General deterministic summary for the resolved city or area(s)
    s = _summarize_group(working)
    lines = [
        f"Traffic summary for {geo_label} ({scope_label}, {s['count']:,} synthetic records):",
        f"- Speed: avg {s['avg_speed']} km/h (min {s['min_speed']}, max {s['max_speed']}, free-flow ref {s['avg_free_flow']} km/h).",
        f"- Vehicles: avg {s['avg_vehicles']:,} (min {s['min_vehicles']:,}, max {s['max_vehicles']:,}, total {s['total_vehicles']:,}).",
        f"- Rainfall: avg {s['avg_rain']} mm.",
        f"- Congestion breakdown: {s['high']} High ({s['high_pct']}%), {s['medium']} Medium, {s['low']} Low.",
        "Source fields: city, area, avg_speed_kmph, free_flow_speed_kmph_reference, vehicle_count_estimated, rainfall_mm_synthetic, congestion_level, timestamp. (Synthetic demonstration data, not live measured traffic.)",
    ]
    return {
        "answer": "\n".join(lines),
        "source_type": "Synthetic Demonstration Data",
        "fields_used": fields_used + ["free_flow_speed_kmph_reference", "rainfall_mm_synthetic"],
        "clarification_needed": False,
    }


def answer_question(
    question: str,
    df: pd.DataFrame,
    model_bundle: dict[str, Any] | None,
    ui_city: str | None = None,
    origin_area: str | None = None,
    destination_area: str | None = None,
    context: dict[str, Any] | None = None,
    load_catalog_fn: Callable[[pd.DataFrame], dict[str, Any]] = build_catalog,
) -> dict[str, Any]:
    catalog = load_catalog_fn(df)
    ctx = dict(context or {})

    # Handle pending clarification if user replied with a candidate choice
    pending = ctx.get("pending_clarification")
    effective_question = question
    if pending and isinstance(pending, dict):
        norm_reply = _normalize_text(question)
        matched_candidate = None
        for cand in pending.get("candidates", []):
            cand_norm = _normalize_text(cand["area"])
            if cand_norm == norm_reply or cand_norm in norm_reply or norm_reply in cand_norm:
                matched_candidate = cand
                break
        if matched_candidate:
            effective_question = f"{pending.get('original_question', '')} {matched_candidate['area']} {matched_candidate['city']}"
            ctx.pop("pending_clarification", None)

    # Stage 1: Optional Gemini query interpretation (strictly validated JSON plan).
    query_plan = None
    if not pending:
        query_plan = gemini_assistant.interpret_question(
            question=question,
            cities=catalog["cities"],
            context=ctx,
        )

    entity_input_text = effective_question
    if query_plan:
        extra_entities = " ".join(query_plan.get("cities", []) + query_plan.get("areas", []))
        if extra_entities:
            entity_input_text = f"{effective_question} {extra_entities}"

    entities = resolve_entities(entity_input_text, catalog, ui_city=ui_city, context=ctx)

    # Route-button context support if user explicitly asks about "selected route" without naming areas
    if (
        not entities["mentioned_areas"]
        and re.search(r"\b(selected route|this route|origin and destination|between start and destination)\b", entities["norm_q"])
        and origin_area
        and destination_area
        and origin_area != destination_area
    ):
        target_city = entities["effective_cities"][0] if entities["effective_cities"] else ui_city
        for a_name in (origin_area, destination_area):
            norm_a = _normalize_text(a_name)
            for rec in catalog["area_by_norm"].get(norm_a, []):
                if not target_city or rec["city"] == target_city:
                    entities["mentioned_areas"].append(rec)
                    break

    # Ask clarification if ambiguous area or city was detected
    if entities["ambiguous_areas"] and not entities["mentioned_areas"]:
        options = [
            f"{rec['area']} ({rec['city']})"
            for rec in entities["ambiguous_areas"][:5]
        ]
        new_ctx = {
            **ctx,
            "pending_clarification": {
                "original_question": question,
                "candidates": entities["ambiguous_areas"][:5],
            },
        }
        clarification_text = (
            f"Did you mean {options[0]}? Please reply with the area name to confirm."
            if len(options) == 1
            else "Your question matches multiple areas. Did you mean: " + ", ".join(options) + "? Please reply with the area name."
        )
        return {
            "answer": clarification_text,
            "city": entities["effective_cities"][0] if entities["effective_cities"] else (ui_city or "Bengaluru"),
            "context": new_ctx,
            "source_type": "Clarification Needed",
            "fields_used": [],
            "clarification_needed": True,
            "llm_used": False,
        }

    time_scope = extract_time_scope(entities["norm_q"])
    if query_plan:
        if query_plan.get("time_scope") == "historical":
            time_scope["use_historical"] = True
        elif query_plan.get("time_scope") == "latest":
            time_scope["use_historical"] = False
        if time_scope["hour"] is None and query_plan.get("hour") is not None:
            time_scope["hour"] = query_plan["hour"]
            time_scope["use_historical"] = True
        if time_scope["day_filter"] is None and query_plan.get("day_of_week") is not None:
            d_idx = query_plan["day_of_week"]
            time_scope["day_filter"] = (DAY_NAMES[d_idx], [d_idx])
            time_scope["use_historical"] = True
        if time_scope["time_window"] is None and query_plan.get("time_window") is not None:
            win_map = {
                "morning": ("morning (06:00-11:59)", list(range(6, 12))),
                "afternoon": ("afternoon (12:00-16:59)", list(range(12, 17))),
                "evening": ("evening (17:00-21:59)", list(range(17, 22))),
                "night": ("night (22:00-05:59)", [22, 23, 0, 1, 2, 3, 4, 5]),
            }
            if query_plan["time_window"] in win_map:
                time_scope["time_window"] = win_map[query_plan["time_window"]]
                time_scope["use_historical"] = True

    extracted_features = extract_prediction_inputs(question, entities["norm_q"], time_scope)
    if query_plan and query_plan.get("prediction_inputs"):
        for k, v in query_plan["prediction_inputs"].items():
            extracted_features.setdefault(k, v)

    intent = _detect_intent(entities["norm_q"], entities, extracted_features, ctx)
    if query_plan and query_plan.get("intent") in {"prediction", "comparison", "general_knowledge"}:
        if query_plan["intent"] == "comparison" and (len(entities["mentioned_areas"]) >= 2 or len(entities["mentioned_cities"]) >= 2):
            intent = "comparison"
        elif query_plan["intent"] == "prediction":
            intent = "prediction"
        elif query_plan["intent"] == "general_knowledge" and not entities["mentioned_areas"] and not entities["mentioned_cities"]:
            intent = "general_knowledge"

    if intent == "greeting":
        result = {
            "answer": (
                "Hello! Ask me anything about traffic across all 6 cities (Bengaluru, Chennai, Delhi, Hyderabad, Mumbai, Pune) and 90 areas — "
                "such as area comparisons, peak hours, averages/min/max, ML congestion predictions with probabilities, or traffic concepts."
            ),
            "source_type": "Assistant Help",
            "fields_used": [],
            "clarification_needed": False,
        }
    elif intent == "general_knowledge":
        result = _handle_general_knowledge(entities["norm_q"], model_bundle)
    elif intent == "prediction":
        result = _handle_prediction(entities, extracted_features, df, model_bundle, ctx)
    elif intent == "comparison":
        result = _handle_comparison(entities, time_scope, df)
    else:
        result = _handle_analytics(entities["norm_q"], entities, time_scope, df)

    if entities["corrections"] and not result.get("clarification_needed"):
        result["answer"] = "Note: " + "; ".join(entities["corrections"]) + ".\n\n" + result["answer"]

    if re.search(r"\b(live traffic|real[- ]?time|tomtom)\b", entities["norm_q"]) and not _live_traffic_configured():
        result["answer"] += "\n\nLive traffic status: TomTom live traffic is not configured, so no live road measurements are available."

    # Stage 3: Optional Gemini grounded explanation of verified deterministic results.
    llm_used = False
    if not result.get("clarification_needed") and intent != "greeting":
        explained = gemini_assistant.explain_verified_result(
            question=question,
            verified_answer=result["answer"],
            source_type=result.get("source_type", "Synthetic Demonstration Data"),
        )
        if explained:
            result["answer"] = explained
            llm_used = True

    resolved_city = (
        entities["effective_cities"][0]
        if entities["effective_cities"]
        else (ctx.get("last_city") or ui_city or "Bengaluru")
    )

    updated_ctx = {
        "last_city": resolved_city,
        "last_areas": entities["mentioned_areas"] if entities["mentioned_areas"] else ctx.get("last_areas", []),
        "last_intent": intent,
        "last_prediction_inputs": result.get("prediction_inputs", ctx.get("last_prediction_inputs")),
    }

    return {
        "answer": result["answer"],
        "city": resolved_city,
        "context": updated_ctx,
        "source_type": result.get("source_type", "Synthetic Demonstration Data"),
        "fields_used": result.get("fields_used", []),
        "clarification_needed": result.get("clarification_needed", False),
        "llm_used": llm_used,
    }
