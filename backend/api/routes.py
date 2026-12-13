"""FastAPI routes for STORMVAULT analytics, reports, inference, and history."""
from __future__ import annotations

import csv
import io
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from backend.config import MODEL_VERSION, MODELS_DIR, MONTH_ORDER
from backend.database.sqlite_store import delete_prediction_history, list_prediction_history
from backend.services.inference import MissingArtifactsError, predict_storm_event
from backend.services.reports import load_json_report, resolve_export_file

router = APIRouter(prefix="/api")


class PredictionRequest(BaseModel):
    event_type: str = Field(..., min_length=1, max_length=100)
    state: str = Field(..., min_length=2, max_length=60)
    month_name: str = Field(..., min_length=3, max_length=20)
    begin_time: int = Field(..., ge=0, le=2359)
    magnitude: Optional[float] = Field(default=None, ge=0.0, le=500.0)
    magnitude_type: Optional[str] = Field(default="NONE", max_length=10)
    begin_lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    begin_lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    save_history: bool = Field(default=True)

    @field_validator("month_name")
    @classmethod
    def validate_month(cls, v: str) -> str:
        clean = v.strip().title()
        if clean not in MONTH_ORDER:
            raise ValueError(f"month_name must be one of {MONTH_ORDER}")
        return clean

    @field_validator("begin_time")
    @classmethod
    def validate_hhmm(cls, v: int) -> int:
        mins = v % 100
        if mins >= 60:
            raise ValueError("begin_time minutes (last two digits) must be between 00 and 59")
        return v


def _require_report(filename: str) -> dict:
    data = load_json_report(filename)
    if data is None:
        raise HTTPException(
            status_code=503,
            detail=f"Report '{filename}' not generated yet. Run train.bat or python -m backend.ml.train_all.",
        )
    return data


@router.get("/health")
def health():
    clf_ready = load_json_report("classification_report.json") is not None
    reg_ready = load_json_report("regression_report.json") is not None
    clu_ready = load_json_report("clustering_report.json") is not None
    feat_ready = load_json_report("feature_analysis_report.json") is not None
    audit_ready = load_json_report("dataset_audit.json") is not None
    n_models = len(list(MODELS_DIR.glob("*.joblib"))) if MODELS_DIR.exists() else 0
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "artifacts_ready": clf_ready and reg_ready and clu_ready and feat_ready and audit_ready,
        "reports": {
            "audit": audit_ready,
            "classification": clf_ready,
            "regression": reg_ready,
            "clustering": clu_ready,
            "features": feat_ready,
        },
        "joblib_artifact_count": n_models,
    }


@router.get("/overview")
def get_overview():
    audit = _require_report("dataset_audit.json")
    clf = _require_report("classification_report.json")
    reg = _require_report("regression_report.json")
    clu = _require_report("clustering_report.json")
    feat = _require_report("feature_analysis_report.json")
    splits = _require_report("split_manifest.json")

    champ_clf = clf["champion"]
    champ_reg = reg["champion"]
    champ_clf_full = next(m for m in clf["models"] if m["slug"] == champ_clf["slug"])

    return {
        "dataset_summary": audit["summary"],
        "split_manifest": splits,
        "kpis": {
            "best_model_name": champ_clf["name"],
            "best_model_slug": champ_clf["slug"],
            "peak_f1_score": champ_clf["validation_f1"],
            "test_f1_score": champ_clf["test_f1"],
            "roc_auc": champ_clf["validation_roc_auc"],
            "test_roc_auc": champ_clf["test_roc_auc"],
            "total_models_trained": clf["total_models"] + reg["total_models"],
            "total_classifiers": clf["total_models"],
            "total_regressors": reg["total_models"],
            "cv_strategy": champ_clf_full["cv"]["strategy"],
            "cv_folds": champ_clf_full["cv"]["n_splits"],
            "cv_mean_f1": champ_clf_full["cv"]["mean_f1"],
            "cv_std_f1": champ_clf_full["cv"]["std_f1"],
            "pca_original_dims": feat["pca"]["original_dimensions"],
            "pca_compressed_dims": feat["pca"]["components_95_var"],
            "pca_retained_variance": feat["pca"]["retained_variance_at_95_target"],
            "pca_compression_pct": feat["pca"]["compression_ratio_pct"],
        },
        "classification_champion": champ_clf,
        "regression_champion": champ_reg,
        "clustering_summary": {
            "selected_k": clu["selected_k"],
            "methods": clu["silhouette_comparison"],
            "disclaimer": clu["disclaimer"],
        },
        "classification_models": [
            {
                "slug": m["slug"],
                "name": m["name"],
                "family": m["family"],
                "is_champion": m["is_champion"],
                "is_subset": m["is_subset"],
                "train_sample_count": m["train_sample_count"],
                "score_type": m["score_type"],
                "accuracy": m["validation_metrics"]["accuracy"],
                "balanced_accuracy": m["validation_metrics"]["balanced_accuracy"],
                "precision": m["validation_metrics"]["precision"],
                "recall": m["validation_metrics"]["recall"],
                "f1_score": m["validation_metrics"]["f1_score"],
                "roc_auc": m["validation_metrics"]["roc_auc"],
                "train_time_sec": m["train_time_sec"],
            }
            for m in clf["models"]
        ],
        "regression_models_summary": [
            {
                "slug": m["slug"],
                "name": m["name"],
                "is_champion": m["is_champion"],
                "mae": m["validation_metrics"]["mae"],
                "rmse": m["validation_metrics"]["rmse"],
                "r2": m["validation_metrics"]["r2"],
                "log_r2": m["validation_metrics"]["log_r2"],
            }
            for m in reg["models"]
        ],
        "top_event_types": audit["event_type_distribution"][:12],
        "monthly_distribution": audit["monthly_distribution"],
        "metadata_options": audit["metadata_options"],
    }


@router.get("/dataset/stats")
def get_dataset_stats():
    audit = _require_report("dataset_audit.json")
    return {
        "dataset_filename": audit["dataset_filename"],
        "dataset_sha256": audit["dataset_sha256"],
        "summary": audit["summary"],
        "event_type_distribution": audit["event_type_distribution"],
        "state_distribution": audit["state_distribution"],
        "monthly_distribution": audit["monthly_distribution"],
        "damage_buckets": audit["damage_buckets"],
        "correlation_matrix": audit["correlation_matrix"],
        "geo_sample": audit["geo_sample"],
        "metadata_options": audit["metadata_options"],
    }


@router.get("/dataset/preview")
def get_dataset_preview(limit: int = Query(50, ge=1, le=100)):
    audit = _require_report("dataset_audit.json")
    return {"rows": audit["preview_rows"][:limit], "total_preview_available": len(audit["preview_rows"])}


@router.get("/dataset/audit")
def get_dataset_audit():
    audit = _require_report("dataset_audit.json")
    splits = load_json_report("split_manifest.json")
    return {
        "summary": audit["summary"],
        "column_audit": audit["column_audit"],
        "split_manifest": splits,
    }


@router.get("/dataset/usa-3d")
def get_usa_3d_map():
    return _require_report("usa_3d_map.json")


@router.get("/models/classification")
def get_classification_models():
    return _require_report("classification_report.json")


@router.get("/models/regression")
def get_regression_models():
    return _require_report("regression_report.json")


@router.get("/models/roc")
def get_roc_curves():
    clf = _require_report("classification_report.json")
    return {
        "models": [
            {
                "slug": m["slug"],
                "name": m["name"],
                "is_champion": m["is_champion"],
                "roc_auc": m["validation_metrics"]["roc_auc"],
                "pr_auc": m["validation_metrics"]["pr_auc"],
                "roc_curve": m["roc_curve"],
                "pr_curve": m["pr_curve"],
            }
            for m in clf["models"]
        ]
    }


@router.get("/models/confusion")
def get_confusion_matrices():
    clf = _require_report("classification_report.json")
    return {
        "models": [
            {
                "slug": m["slug"],
                "name": m["name"],
                "is_champion": m["is_champion"],
                "validation_confusion": m["validation_metrics"]["confusion_matrix"],
                "test_confusion": m["test_metrics"]["confusion_matrix"],
                "validation_metrics": m["validation_metrics"],
                "test_metrics": m["test_metrics"],
            }
            for m in clf["models"]
        ]
    }


@router.get("/models/cross-validation")
def get_cross_validation():
    clf = _require_report("classification_report.json")
    return {
        "models": [
            {
                "slug": m["slug"],
                "name": m["name"],
                "is_champion": m["is_champion"],
                "is_subset": m["is_subset"],
                "train_sample_count": m["train_sample_count"],
                "cv": m["cv"],
            }
            for m in clf["models"]
        ]
    }


@router.get("/clustering/results")
def get_clustering_results():
    return _require_report("clustering_report.json")


@router.get("/features/importance")
def get_feature_importance():
    feat = _require_report("feature_analysis_report.json")
    return {
        "feature_space": feat["feature_space"],
        "correlation_top20": feat["correlation_top20"],
        "mutual_information_top20": feat["mutual_information_top20"],
        "embedded_l1_top20": feat["embedded_l1_top20"],
        "embedded_rf_top20": feat["embedded_rf_top20"],
        "forward_selection": feat["forward_selection"],
        "backward_selection": feat["backward_selection"],
        "permutation_importance": feat["permutation_importance"],
        "combined_top25": feat["combined_top25"],
    }


@router.get("/features/pca")
def get_pca_results():
    feat = _require_report("feature_analysis_report.json")
    return feat["pca"]


@router.post("/predict")
def post_predict(req: PredictionRequest):
    try:
        return predict_storm_event(req.model_dump(), save_history=req.save_history)
    except MissingArtifactsError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Inference error: {exc}") from exc


@router.get("/history")
def get_history(
    search: Optional[str] = Query(None),
    event_type: Optional[str] = Query(None),
    state: Optional[str] = Query(None),
    predicted_class: Optional[int] = Query(None, ge=0, le=1),
    limit: int = Query(200, ge=1, le=1000),
):
    rows = list_prediction_history(
        search=search,
        event_type=event_type,
        state=state,
        predicted_class=predicted_class,
        limit=limit,
    )
    return {"count": len(rows), "items": rows}


@router.delete("/history")
def remove_history(id: Optional[int] = Query(None)):
    deleted = delete_prediction_history(record_id=id)
    return {"deleted_count": deleted}


@router.get("/export/history.csv")
def export_history_csv():
    rows = list_prediction_history(limit=1000)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "id", "timestamp", "event_type", "state", "month_name", "begin_time",
        "magnitude", "magnitude_type", "begin_lat", "begin_lon",
        "model_name", "model_version", "predicted_class", "predicted_label",
        "prediction_score", "score_type", "threshold", "regression_estimate_usd",
        "regression_model_name", "agreement_ratio", "warnings",
    ])
    for r in rows:
        writer.writerow([
            r["id"], r["timestamp"], r["event_type"], r["state"], r["month_name"], r["begin_time"],
            r["magnitude"], r["magnitude_type"], r["begin_lat"], r["begin_lon"],
            r["model_name"], r["model_version"], r["predicted_class"], r["predicted_label"],
            r["prediction_score"], r["score_type"], r["threshold"], r["regression_estimate_usd"],
            r["regression_model_name"], r["agreement_ratio"], "; ".join(r["warnings"]),
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=stormvault_prediction_history.csv"},
    )


@router.get("/export/{report_name}")
def export_report(report_name: str):
    path = resolve_export_file(report_name)
    if path is None:
        raise HTTPException(status_code=404, detail=f"Export '{report_name}' not found.")
    media_type = "text/csv" if path.suffix == ".csv" else "application/json"
    return FileResponse(path=path, filename=path.name, media_type=media_type)
