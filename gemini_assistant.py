import hashlib
import json
import math
import os
import re
from typing import Any

from google import genai
from google.genai import types


GEMINI_MODEL = "gemini-2.5-flash"
ALLOWED_INTENTS = {
    "analytics",
    "comparison",
    "prediction",
    "general_knowledge",
    "greeting",
}
ALLOWED_TIME_WINDOWS = {"morning", "afternoon", "evening", "night"}
ALLOWED_PREDICTION_FEATURES = {
    "avg_speed_kmph",
    "free_flow_speed_kmph_reference",
    "hour",
    "day_of_week",
    "rainfall_mm_synthetic",
    "vehicle_count_estimated",
}

_verified_key_hashes: dict[str, bool] = {}


def _get_api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "PASTE_YOUR_KEY_HERE":
        return None
    return key


def _get_verified_client() -> genai.Client | None:
    api_key = _get_api_key()
    if not api_key:
        return None

    key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    try:
        client = genai.Client(api_key=api_key, http_options={"timeout": 12000})
        if key_hash not in _verified_key_hashes:
            model_info = client.models.get(model=GEMINI_MODEL)
            supported = bool(model_info and GEMINI_MODEL in str(getattr(model_info, "name", GEMINI_MODEL)))
            _verified_key_hashes[key_hash] = supported
        if not _verified_key_hashes.get(key_hash):
            return None
        return client
    except Exception:
        _verified_key_hashes[key_hash] = False
        return None


def validate_query_plan(raw_data: Any) -> dict[str, Any] | None:
    if not isinstance(raw_data, dict):
        return None

    intent = raw_data.get("intent")
    if intent not in ALLOWED_INTENTS:
        return None

    def _clean_str_list(val: Any) -> list[str]:
        if not isinstance(val, list):
            return []
        out = []
        for item in val[:6]:
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned and len(cleaned) <= 60:
                    out.append(cleaned)
        return out

    time_scope = raw_data.get("time_scope")
    if time_scope not in ("latest", "historical", None):
        time_scope = None

    hour = raw_data.get("hour")
    if isinstance(hour, bool) or not isinstance(hour, int) or not (0 <= hour <= 23):
        hour = None

    day_of_week = raw_data.get("day_of_week")
    if isinstance(day_of_week, bool) or not isinstance(day_of_week, int) or not (0 <= day_of_week <= 6):
        day_of_week = None

    time_window = raw_data.get("time_window")
    if time_window not in ALLOWED_TIME_WINDOWS:
        time_window = None

    raw_pred = raw_data.get("prediction_inputs")
    prediction_inputs: dict[str, float | int] = {}
    if isinstance(raw_pred, dict):
        for k, v in raw_pred.items():
            if k not in ALLOWED_PREDICTION_FEATURES:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            num = float(v)
            if not math.isfinite(num) or num < 0:
                continue
            if k == "hour":
                iv = int(round(num))
                if 0 <= iv <= 23:
                    prediction_inputs[k] = iv
            elif k == "day_of_week":
                iv = int(round(num))
                if 0 <= iv <= 6:
                    prediction_inputs[k] = iv
            elif k == "vehicle_count_estimated":
                prediction_inputs[k] = int(round(num))
            else:
                prediction_inputs[k] = round(num, 2)

    return {
        "intent": intent,
        "cities": _clean_str_list(raw_data.get("cities")),
        "areas": _clean_str_list(raw_data.get("areas")),
        "time_scope": time_scope,
        "hour": hour,
        "day_of_week": day_of_week,
        "time_window": time_window,
        "prediction_inputs": prediction_inputs,
    }


def interpret_question(
    question: str,
    cities: list[str],
    context: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    client = _get_verified_client()
    if client is None:
        return None

    ctx_summary = {
        "last_city": (context or {}).get("last_city"),
        "last_areas": [a.get("area") for a in ((context or {}).get("last_areas") or []) if isinstance(a, dict)],
        "last_intent": (context or {}).get("last_intent"),
    }
    prompt = (
        "Interpret the user's traffic question into a strict JSON query plan.\n"
        f"Supported cities: {cities}\n"
        f"Previous conversation context: {json.dumps(ctx_summary)}\n"
        f"User question: {question}\n\n"
        "Return ONLY valid JSON with keys:\n"
        '- "intent": one of "analytics", "comparison", "prediction", "general_knowledge", "greeting"\n'
        '- "cities": list of city names mentioned (empty list if none)\n'
        '- "areas": list of area names mentioned (empty list if none)\n'
        '- "time_scope": "latest" or "historical" or null\n'
        '- "hour": integer 0-23 or null\n'
        '- "day_of_week": integer 0 (Monday) to 6 (Sunday) or null\n'
        '- "time_window": one of "morning", "afternoon", "evening", "night", or null\n'
        '- "prediction_inputs": object with any user-provided keys from '
        '["avg_speed_kmph", "free_flow_speed_kmph_reference", "hour", "day_of_week", "rainfall_mm_synthetic", "vehicle_count_estimated"]\n'
    )
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            return None
        parsed = json.loads(raw_text)
        return validate_query_plan(parsed)
    except Exception:
        return None


def _extract_numeric_tokens(text: str) -> set[float]:
    tokens = set()
    for match in re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", text):
        try:
            tokens.add(float(match.replace(",", "")))
        except ValueError:
            continue
    return tokens


def _contains_unverified_numbers(explanation: str, verified_text: str, question: str) -> bool:
    allowed = _extract_numeric_tokens(verified_text) | _extract_numeric_tokens(question)
    # Allow common structural numbers (like 6 cities, 20% test split, 30 days) only if in verified text
    found = _extract_numeric_tokens(explanation)
    for num in found:
        if not any(abs(num - a) < 1e-6 for a in allowed):
            return True
    return False


def explain_verified_result(
    question: str,
    verified_answer: str,
    source_type: str,
) -> str | None:
    client = _get_verified_client()
    if client is None:
        return None

    prompt = (
        "You are explaining verified traffic analytics or ML predictions to a user.\n"
        "STRICT RULES:\n"
        "1. Use ONLY the numbers and facts present in the Verified Result below.\n"
        "2. Do NOT invent, estimate, or add any new traffic measurements, speeds, counts, or probabilities.\n"
        "3. Preserve the distinction between synthetic demonstration data, ML model estimates (not guaranteed outcomes), and general knowledge.\n"
        "4. Keep the source fields note intact.\n\n"
        f"User Question: {question}\n"
        f"Source Type: {source_type}\n"
        f"Verified Result:\n{verified_answer}\n"
    )
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            return None
        if _contains_unverified_numbers(text, verified_answer, question):
            return None
        return text
    except Exception:
        return None
