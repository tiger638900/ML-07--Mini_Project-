"""Real-time local ML inference service using persisted joblib pipelines."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.config import (
    HAIL_EVENT_TYPES,
    MODEL_VERSION,
    MODELS_DIR,
    MONTH_TO_NUM,
    WIND_EVENT_TYPES,
)
from backend.database.sqlite_store import save_prediction_record
from backend.ml.preprocessing import RAW_FEATURE_COLUMNS
from backend.services.reports import load_json_report


class MissingArtifactsError(RuntimeError):
    """Raised when trained model artifacts are not yet available on disk."""


@lru_cache(maxsize=40)
def _load_pipeline(artifact_name: str):
    path = MODELS_DIR / artifact_name
    if not path.exists():
        raise MissingArtifactsError(f"Required model artifact missing: {artifact_name}")
    return joblib.load(path)


@lru_cache(maxsize=1)
def _load_dev_reference() -> pd.DataFrame | None:
    path = MODELS_DIR / "dev_reference_events.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def clear_model_cache() -> None:
    """Clear in-memory joblib cache (e.g., after retraining)."""
    _load_pipeline.cache_clear()
    _load_dev_reference.cache_clear()


def _check_input_warnings(payload: dict[str, Any], audit_report: dict | None) -> list[str]:
    """Generate honest out-of-distribution and unit-consistency warnings."""
    warnings: list[str] = []
    ev = payload["event_type"]
    st = payload["state"].upper()
    mag = payload.get("magnitude")
    mag_type = (payload.get("magnitude_type") or "NONE").upper()
    lat = payload.get("begin_lat")
    lon = payload.get("begin_lon")

    if audit_report:
        known_events = set(audit_report["metadata_options"]["event_types"])
        known_states = set(audit_report["metadata_options"]["states"])
        if ev not in known_events:
            warnings.append(f"Event type '{ev}' was unseen in 2024 NOAA training metadata; one-hot encoding treats it as unknown.")
        if st not in known_states:
            warnings.append(f"State/zone '{st}' was unseen in 2024 NOAA training metadata.")

    if ev in WIND_EVENT_TYPES:
        if mag is None:
            warnings.append(f"{ev} typically records wind gust/sustained magnitude in knots; missing magnitude uses unit-masked zero.")
        elif mag < 20 or mag > 130:
            warnings.append(f"Wind magnitude {mag} kt is outside the typical 20-130 kt NOAA range (out-of-distribution).")
    elif ev in HAIL_EVENT_TYPES:
        if mag is None:
            warnings.append(f"{ev} typically records hail diameter in inches; missing magnitude uses unit-masked zero.")
        elif mag < 0.25 or mag > 7.5:
            warnings.append(f"Hail diameter {mag} in is outside the 2024 NOAA observed range (0.25-7.02 in).")
        if mag_type != "NONE":
            warnings.append("NOAA hail records do not use wind MAGNITUDE_TYPE codes (EG/MG/MS/ES).")
    else:
        if mag is not None:
            warnings.append(f"NOAA 2024 records do not normally record MAGNITUDE for '{ev}'; unit-aware features treat it as non-wind/non-hail.")

    if (lat is None) ^ (lon is None):
        warnings.append("Only one coordinate (latitude or longitude) was provided; both are required for spatial positioning.")
    elif lat is not None and lon is not None:
        if not (-15.0 <= lat <= 72.0 and -180.0 <= lon <= 180.0):
            warnings.append("Provided coordinates fall outside standard US states/territories bounds in NOAA 2024 records.")
    else:
        warnings.append("Coordinates omitted: imputed using training medians with has_coordinates=0 (typical for NWS zone-level events).")

    return warnings


def _find_similar_dev_events(payload: dict[str, Any], top_k: int = 5) -> list[dict]:
    """Retrieve similar historical events strictly from development data (Train+Val, never Test)."""
    dev_df = _load_dev_reference()
    if dev_df is None or dev_df.empty:
        return []

    sub = dev_df[dev_df["EVENT_TYPE"] == payload["event_type"]].copy()
    if sub.empty:
        sub = dev_df[dev_df["STATE"] == payload["state"].upper()].copy()
    if sub.empty:
        return []

    target_month = MONTH_TO_NUM.get(payload["month_name"], 6)
    sub_months = sub["MONTH_NAME"].map(MONTH_TO_NUM).fillna(6)
    month_diff = np.abs(sub_months - target_month)
    month_dist = np.minimum(month_diff, 12 - month_diff) / 6.0

    state_penalty = (sub["STATE"] != payload["state"].upper()).astype(float) * 1.5

    mag_penalty = np.zeros(len(sub), dtype=float)
    if payload.get("magnitude") is not None:
        valid_mag = sub["MAGNITUDE"].notna()
        mag_diff = np.abs(sub["MAGNITUDE"].fillna(payload["magnitude"]) - payload["magnitude"])
        scale = 20.0 if payload["event_type"] in WIND_EVENT_TYPES else 1.5
        mag_penalty = np.where(valid_mag, mag_diff / scale, 0.75)

    geo_penalty = np.zeros(len(sub), dtype=float)
    if payload.get("begin_lat") is not None and payload.get("begin_lon") is not None:
        has_geo = sub["BEGIN_LAT"].notna() & sub["BEGIN_LON"].notna()
        d_lat = sub["BEGIN_LAT"].fillna(payload["begin_lat"]) - payload["begin_lat"]
        d_lon = sub["BEGIN_LON"].fillna(payload["begin_lon"]) - payload["begin_lon"]
        geo_dist = np.sqrt(d_lat ** 2 + d_lon ** 2) / 10.0
        geo_penalty = np.where(has_geo, np.minimum(geo_dist, 3.0), 1.0)

    sub["sim_distance"] = state_penalty + month_dist + mag_penalty + geo_penalty
    nearest = sub.nsmallest(top_k, "sim_distance")

    results = []
    for _, r in nearest.iterrows():
        results.append({
            "event_id": int(r["EVENT_ID"]),
            "episode_id": int(r["EPISODE_ID"]),
            "event_type": str(r["EVENT_TYPE"]),
            "state": str(r["STATE"]),
            "month_name": str(r["MONTH_NAME"]),
            "begin_date_time": str(r["BEGIN_DATE_TIME"]),
            "magnitude": None if pd.isna(r["MAGNITUDE"]) else float(r["MAGNITUDE"]),
            "magnitude_type": None if pd.isna(r["MAGNITUDE_TYPE"]) else str(r["MAGNITUDE_TYPE"]),
            "damage_property_str": str(r["DAMAGE_PROPERTY"]),
            "damage_property_usd": float(r["DAMAGE_PROPERTY_USD"]),
            "damage_occurred": int(r["PROPERTY_DAMAGE_OCCURRED"]),
        })
    return results


def predict_storm_event(payload: dict[str, Any], save_history: bool = True) -> dict[str, Any]:
    """Run live classification + conditional regression inference from saved joblib artifacts."""
    clf_report = load_json_report("classification_report.json")
    reg_report = load_json_report("regression_report.json")
    audit_report = load_json_report("dataset_audit.json")

    if not clf_report or not reg_report:
        raise MissingArtifactsError(
            "Trained classification or regression reports are missing. Run train.bat or python -m backend.ml.train_all first."
        )

    threshold = float(payload.get("threshold", 0.5))
    input_row = pd.DataFrame(
        [
            {
                "EVENT_TYPE": payload["event_type"],
                "STATE": payload["state"].upper(),
                "MONTH_NAME": payload["month_name"],
                "BEGIN_TIME": int(payload["begin_time"]),
                "MAGNITUDE": payload.get("magnitude"),
                "MAGNITUDE_TYPE": payload.get("magnitude_type") or "NONE",
                "BEGIN_LAT": payload.get("begin_lat"),
                "BEGIN_LON": payload.get("begin_lon"),
            }
        ],
        columns=RAW_FEATURE_COLUMNS,
    )

    warnings = _check_input_warnings(payload, audit_report)

    # Run every trained classifier artifact
    all_clf_predictions = []
    champion_slug = clf_report["champion"]["slug"]
    champion_result = None

    for m in clf_report["models"]:
        slug = m["slug"]
        pipe = _load_pipeline(f"clf_{slug}.joblib")
        est = pipe.named_steps["classifier"]
        X_proc = pipe.named_steps["preprocessor"].transform(input_row)
        score_type = m["score_type"]

        if score_type == "probability" and hasattr(est, "predict_proba"):
            probs = est.predict_proba(X_proc)
            pos_prob = float(probs[0, 1]) if probs.shape[1] == 2 else 0.0
            pred_cls = int(pos_prob >= threshold)
            entry = {
                "slug": slug,
                "name": m["name"],
                "family": m["family"],
                "is_champion": bool(m["is_champion"]),
                "score_type": "probability",
                "probability": round(pos_prob, 4),
                "decision_score": None,
                "predicted_class": pred_cls,
                "predicted_label": "Positive Property Damage" if pred_cls == 1 else "Zero Property Damage",
            }
        else:
            margin = float(est.decision_function(X_proc)[0]) if hasattr(est, "decision_function") else float(est.predict(X_proc)[0])
            pred_cls = int(margin >= 0.0) if hasattr(est, "decision_function") else int(est.predict(X_proc)[0])
            entry = {
                "slug": slug,
                "name": m["name"],
                "family": m["family"],
                "is_champion": bool(m["is_champion"]),
                "score_type": "decision_margin",
                "probability": None,
                "decision_score": round(margin, 4),
                "predicted_class": pred_cls,
                "predicted_label": "Positive Property Damage" if pred_cls == 1 else "Zero Property Damage",
            }

        all_clf_predictions.append(entry)
        if slug == champion_slug:
            champion_result = entry

    if champion_result is None:
        raise MissingArtifactsError(f"Champion classifier artifact clf_{champion_slug}.joblib could not be evaluated.")

    positive_votes = sum(1 for p in all_clf_predictions if p["predicted_class"] == 1)
    same_as_champion = sum(1 for p in all_clf_predictions if p["predicted_class"] == champion_result["predicted_class"])
    agreement_ratio = round(same_as_champion / len(all_clf_predictions), 4)

    # Conditional positive-loss regression inference
    reg_champ_slug = reg_report["champion"]["slug"]
    reg_predictions = []
    reg_champ_usd = None

    for rm in reg_report["models"]:
        r_slug = rm["slug"]
        r_pipe = _load_pipeline(f"reg_{r_slug}.joblib")
        pred_usd = float(max(0.0, r_pipe.predict(input_row)[0]))
        r_entry = {
            "slug": r_slug,
            "name": rm["name"],
            "family": rm["family"],
            "is_champion": bool(rm["is_champion"]),
            "estimated_damage_usd": round(pred_usd, 2),
        }
        reg_predictions.append(r_entry)
        if r_slug == reg_champ_slug:
            reg_champ_usd = round(pred_usd, 2)

    similar_events = _find_similar_dev_events(payload, top_k=5)

    response = {
        "model_version": MODEL_VERSION,
        "inputs": payload,
        "threshold": threshold,
        "champion_classification": champion_result,
        "model_agreement": {
            "agree_with_champion_count": same_as_champion,
            "positive_vote_count": positive_votes,
            "total_models": len(all_clf_predictions),
            "agreement_ratio": agreement_ratio,
            "disclaimer": "Model agreement reflects consensus across trained classifiers, NOT calibrated probability or confidence.",
        },
        "conditional_regression": {
            "champion_name": reg_report["champion"]["name"],
            "champion_slug": reg_champ_slug,
            "estimated_damage_usd": reg_champ_usd,
            "conditioning_label": "Conditional positive-loss estimate (USD given positive property damage occurs; reported estimates are historical NOAA approximations).",
            "all_regressors": reg_predictions,
        },
        "all_classifiers": all_clf_predictions,
        "warnings": warnings,
        "similar_development_events": similar_events,
    }

    if save_history:
        history_id = save_prediction_record(
            {
                "event_type": payload["event_type"],
                "state": payload["state"].upper(),
                "month_name": payload["month_name"],
                "begin_time": payload["begin_time"],
                "magnitude": payload.get("magnitude"),
                "magnitude_type": payload.get("magnitude_type"),
                "begin_lat": payload.get("begin_lat"),
                "begin_lon": payload.get("begin_lon"),
                "inputs": payload,
                "model_name": champion_result["name"],
                "model_version": MODEL_VERSION,
                "predicted_class": champion_result["predicted_class"],
                "predicted_label": champion_result["predicted_label"],
                "prediction_score": champion_result["probability"] if champion_result["probability"] is not None else champion_result["decision_score"],
                "score_type": champion_result["score_type"],
                "threshold": threshold,
                "regression_estimate_usd": reg_champ_usd,
                "regression_model_name": reg_report["champion"]["name"],
                "agreement_ratio": agreement_ratio,
                "warnings": warnings,
            }
        )
        response["history_id"] = history_id

    return response
