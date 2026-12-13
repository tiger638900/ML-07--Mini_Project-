"""Export precomputed ML JSON reports and CSVs into frontend/public/static-api for static hosting (e.g., Vercel)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from backend.config import BASE_DIR, EXPORTS_DIR, REPORTS_DIR
from backend.api.routes import (
    get_clustering_results,
    get_feature_importance,
    get_overview,
    get_pca_results,
)

STATIC_API_DIR = BASE_DIR / "frontend" / "public" / "static-api"


def export_static_api() -> Path:
    STATIC_API_DIR.mkdir(parents=True, exist_ok=True)
    exports_dir = STATIC_API_DIR / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    payloads = {
        "overview.json": get_overview(),
        "classification.json": json.loads((REPORTS_DIR / "classification_report.json").read_text(encoding="utf-8")),
        "regression.json": json.loads((REPORTS_DIR / "regression_report.json").read_text(encoding="utf-8")),
        "clustering.json": get_clustering_results(),
        "features_importance.json": get_feature_importance(),
        "features_pca.json": get_pca_results(),
        "usa_3d_map.json": json.loads((REPORTS_DIR / "usa_3d_map.json").read_text(encoding="utf-8")),
    }

    for filename, data in payloads.items():
        (STATIC_API_DIR / filename).write_text(json.dumps(data), encoding="utf-8")

    for csv_name in (
        "classification_leaderboard.csv",
        "regression_leaderboard.csv",
        "clustering_summary.csv",
        "feature_importance.csv",
        "pca_comparison.csv",
    ):
        src = EXPORTS_DIR / csv_name
        if src.exists():
            shutil.copy2(src, exports_dir / csv_name)

    return STATIC_API_DIR


if __name__ == "__main__":
    out_dir = export_static_api()
    files = list(out_dir.rglob("*"))
    print(f"Exported static API files to {out_dir}:")
    for f in files:
        if f.is_file():
            print(f"  {f.relative_to(out_dir)} ({f.stat().st_size / 1024:.1f} KB)")
