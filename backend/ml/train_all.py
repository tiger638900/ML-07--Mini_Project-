"""Master reproducible ML training pipeline orchestrator for STORMVAULT."""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import fastapi
import joblib
import numpy as np
import pandas as pd
import pydantic
import scipy
import sklearn

from backend.config import MODEL_VERSION, REPORTS_DIR, ensure_directories
from backend.ml.audit import run_dataset_audit
from backend.ml.classification import run_classification_training
from backend.ml.clustering import run_clustering_analysis
from backend.ml.feature_selection import run_feature_analysis
from backend.ml.regression import run_regression_training
from backend.ml.splitting import create_or_load_splits


def run_all(force_resplit: bool = False) -> dict:
    """Execute all ML phases sequentially and persist a full training manifest."""
    ensure_directories()
    t_start = time.perf_counter()

    print("=== Phase 1: Dataset Audit ===")
    audit_rep = run_dataset_audit()

    print("\n=== Phase 2: Episode-Grouped Splitting ===")
    split_rep = create_or_load_splits(force_recompute=force_resplit)

    print("\n=== Phase 3: Classification Training (17 Models + 5-Fold GroupKFold) ===")
    clf_rep = run_classification_training()

    print("\n=== Phase 4: Regression Training (12 Conditional Positive-Loss Models) ===")
    reg_rep = run_regression_training()

    print("\n=== Phase 5: Unsupervised Clustering (5 Methods + Dendrogram) ===")
    clu_rep = run_clustering_analysis()

    print("\n=== Phase 6: Feature Selection & PCA Compression ===")
    feat_rep = run_feature_analysis()

    total_sec = round(time.perf_counter() - t_start, 2)
    manifest = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_pipeline_time_sec": total_sec,
        "dataset_filename": audit_rep["dataset_filename"],
        "dataset_sha256": audit_rep["dataset_sha256"],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
            "fastapi": fastapi.__version__,
            "pydantic": pydantic.__version__,
        },
        "summary": {
            "classification_champion": clf_rep["champion"],
            "regression_champion": reg_rep["champion"],
            "clustering_selected_k": clu_rep["selected_k"],
            "pca_95_components": feat_rep["pca"]["components_95_var"],
            "pca_original_dimensions": feat_rep["pca"]["original_dimensions"],
            "split_manifest": split_rep["manifest"],
        },
    }

    with open(REPORTS_DIR / "training_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n=== STORMVAULT Training Complete in {total_sec}s ===")
    return manifest


if __name__ == "__main__":
    run_all()
