"""Report loader service with graceful missing-report handling."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.config import EXPORTS_DIR, REPORTS_DIR


def load_json_report(filename: str) -> dict[str, Any] | None:
    """Load a saved JSON report from reports/ or return None if unavailable."""
    path = REPORTS_DIR / filename
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_export_file(report_name: str) -> Path | None:
    """Resolve an allowed CSV or JSON export file cleanly."""
    safe_name = Path(report_name).name
    allowed_exports = {
        "classification_leaderboard": EXPORTS_DIR / "classification_leaderboard.csv",
        "regression_leaderboard": EXPORTS_DIR / "regression_leaderboard.csv",
        "dataset_audit": EXPORTS_DIR / "dataset_audit.csv",
        "event_type_distribution": EXPORTS_DIR / "event_type_distribution.csv",
        "clustering_summary": EXPORTS_DIR / "clustering_summary.csv",
        "feature_importance": EXPORTS_DIR / "feature_importance.csv",
        "pca_comparison": EXPORTS_DIR / "pca_comparison.csv",
        "classification_report": REPORTS_DIR / "classification_report.json",
        "regression_report": REPORTS_DIR / "regression_report.json",
        "clustering_report": REPORTS_DIR / "clustering_report.json",
        "feature_analysis_report": REPORTS_DIR / "feature_analysis_report.json",
        "training_manifest": REPORTS_DIR / "training_manifest.json",
        "split_manifest": REPORTS_DIR / "split_manifest.json",
    }
    key = safe_name.replace(".csv", "").replace(".json", "")
    path = allowed_exports.get(key)
    if path and path.exists():
        return path
    return None
