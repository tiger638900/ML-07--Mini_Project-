"""Phase 6: Feature selection, permutation importance, and PCA compression experiments."""
from __future__ import annotations

import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from backend.config import EXPORTS_DIR, MODELS_DIR, RANDOM_SEED, REPORTS_DIR, ensure_directories
from backend.ml.evaluation import compute_classification_metrics
from backend.ml.preprocessing import (
    RAW_FEATURE_COLUMNS,
    build_preprocessor,
    get_clean_feature_names,
    load_raw_dataset,
    prepare_supervised_targets,
)
from backend.ml.splitting import create_or_load_splits


def run_feature_analysis() -> dict:
    """Execute correlation, MI, forward/backward wrapper, embedded, permutation, and PCA experiments."""
    ensure_directories()
    splits = create_or_load_splits()
    raw_df = load_raw_dataset()
    df = prepare_supervised_targets(raw_df)

    train_df = df.loc[splits["train_idx"]].reset_index(drop=True)
    val_df = df.loc[splits["val_idx"]].reset_index(drop=True)

    X_train_raw = train_df[RAW_FEATURE_COLUMNS]
    y_train = train_df["PROPERTY_DAMAGE_OCCURRED"].astype(int).to_numpy()
    g_train = train_df["EPISODE_ID"].to_numpy()

    X_val_raw = val_df[RAW_FEATURE_COLUMNS]
    y_val = val_df["PROPERTY_DAMAGE_OCCURRED"].astype(int).to_numpy()

    prep = build_preprocessor(mode="scaled")
    X_train = prep.fit_transform(X_train_raw)
    X_val = prep.transform(X_val_raw)
    feature_names = get_clean_feature_names(prep)

    # 1. Pearson correlation with target on training set
    print("[Feature Lab] Computing Pearson correlations...")
    corrs = []
    y_centered = y_train - y_train.mean()
    y_norm = np.linalg.norm(y_centered)
    for j, fname in enumerate(feature_names):
        col = X_train[:, j]
        col_c = col - col.mean()
        denom = np.linalg.norm(col_c) * y_norm
        r = float(np.dot(col_c, y_centered) / denom) if denom > 1e-12 else 0.0
        corrs.append({"feature": fname, "pearson_r": round(r, 4), "abs_r": round(abs(r), 4)})
    corrs_sorted = sorted(corrs, key=lambda x: x["abs_r"], reverse=True)

    # 2. Mutual Information on reproducible 12,000-row train subset
    print("[Feature Lab] Computing Mutual Information...")
    rng = np.random.RandomState(RANDOM_SEED)
    mi_idx = np.sort(rng.choice(len(y_train), size=min(12000, len(y_train)), replace=False))
    mi_scores = mutual_info_classif(X_train[mi_idx], y_train[mi_idx], random_state=RANDOM_SEED)
    mi_list = sorted(
        [
            {"feature": feature_names[j], "mutual_info": round(float(mi_scores[j]), 5)}
            for j in range(len(feature_names))
        ],
        key=lambda x: x["mutual_info"],
        reverse=True,
    )

    # Candidate pool for wrapper methods: top 25 features by MI
    top_k_indices = np.argsort(mi_scores)[::-1][:25]
    top_k_names = [feature_names[j] for j in top_k_indices]

    sfs_idx = np.sort(rng.choice(len(y_train), size=min(6000, len(y_train)), replace=False))
    X_sfs = X_train[sfs_idx][:, top_k_indices]
    y_sfs = y_train[sfs_idx]
    g_sfs = g_train[sfs_idx]
    gkf3 = list(GroupKFold(n_splits=3).split(X_sfs, y_sfs, g_sfs))

    # 3. Forward Feature Selection (group-safe CV)
    print("[Feature Lab] Running Forward Feature Selection (top 25 -> 12)...")
    t0 = time.perf_counter()
    sfs_fwd = SequentialFeatureSelector(
        LogisticRegression(max_iter=500, random_state=RANDOM_SEED),
        n_features_to_select=12,
        direction="forward",
        scoring="f1",
        cv=gkf3,
        n_jobs=-1,
    )
    sfs_fwd.fit(X_sfs, y_sfs)
    fwd_selected = [top_k_names[i] for i, flag in enumerate(sfs_fwd.get_support()) if flag]
    fwd_time = round(time.perf_counter() - t0, 2)

    # 4. Backward Feature Selection (group-safe CV)
    print("[Feature Lab] Running Backward Feature Selection (top 25 -> 12)...")
    t0 = time.perf_counter()
    sfs_bwd = SequentialFeatureSelector(
        LogisticRegression(max_iter=500, random_state=RANDOM_SEED),
        n_features_to_select=12,
        direction="backward",
        scoring="f1",
        cv=gkf3,
        n_jobs=-1,
    )
    sfs_bwd.fit(X_sfs, y_sfs)
    bwd_selected = [top_k_names[i] for i, flag in enumerate(sfs_bwd.get_support()) if flag]
    bwd_time = round(time.perf_counter() - t0, 2)

    # 5. Embedded Feature Selection: L1 Logistic Regression & Random Forest Gini
    print("[Feature Lab] Running Embedded Selection (L1 Logistic + RF)...")
    l1_lr = LogisticRegression(penalty="l1", solver="liblinear", C=0.2, max_iter=500, random_state=RANDOM_SEED)
    l1_lr.fit(X_train, y_train)
    l1_coefs = np.abs(l1_lr.coef_[0])
    l1_nonzero_count = int(np.sum(l1_coefs > 1e-5))
    l1_ranked = sorted(
        [
            {"feature": feature_names[j], "abs_l1_coef": round(float(l1_coefs[j]), 4)}
            for j in range(len(feature_names))
        ],
        key=lambda x: x["abs_l1_coef"],
        reverse=True,
    )

    rf_path = MODELS_DIR / "clf_random_forest.joblib"
    if rf_path.exists():
        rf_pipe = joblib.load(rf_path)
        rf_est = rf_pipe.named_steps["classifier"]
        rf_prep = rf_pipe.named_steps["preprocessor"]
        rf_names = get_clean_feature_names(rf_prep)
    else:
        rf_est = RandomForestClassifier(
            n_estimators=120, max_depth=18, min_samples_leaf=5, random_state=RANDOM_SEED, n_jobs=-1
        ).fit(X_train, y_train)
        rf_names = feature_names

    rf_imp = sorted(
        [
            {"feature": rf_names[j], "gini_importance": round(float(rf_est.feature_importances_[j]), 5)}
            for j in range(len(rf_names))
        ],
        key=lambda x: x["gini_importance"],
        reverse=True,
    )

    # 6. Permutation Importance on Validation partition (grouped raw columns)
    print("[Feature Lab] Computing Validation Permutation Importance...")
    champ_path = MODELS_DIR / "clf_gradient_boosting.joblib"
    if not champ_path.exists():
        champ_path = rf_path
    if champ_path.exists():
        perm_pipe = joblib.load(champ_path)
    else:
        from sklearn.pipeline import Pipeline
        perm_pipe = Pipeline([("preprocessor", prep), ("classifier", rf_est)])

    perm_idx = np.sort(rng.choice(len(val_df), size=min(4000, len(val_df)), replace=False))
    perm_res = permutation_importance(
        perm_pipe,
        X_val_raw.iloc[perm_idx],
        y_val[perm_idx],
        n_repeats=5,
        scoring="f1",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    raw_col_labels = {
        "EVENT_TYPE": "Event Type (50 hazard classes)",
        "STATE": "State / Territory",
        "MONTH_NAME": "Calendar Month / Season",
        "BEGIN_TIME": "Start Time (HHMM)",
        "MAGNITUDE": "Event Magnitude (unit-aware)",
        "MAGNITUDE_TYPE": "Magnitude Measurement Type",
        "BEGIN_LAT": "Starting Latitude",
        "BEGIN_LON": "Starting Longitude",
    }
    perm_list = sorted(
        [
            {
                "raw_feature": RAW_FEATURE_COLUMNS[j],
                "label": raw_col_labels.get(RAW_FEATURE_COLUMNS[j], RAW_FEATURE_COLUMNS[j]),
                "importance_mean": round(float(perm_res.importances_mean[j]), 5),
                "importance_std": round(float(perm_res.importances_std[j]), 5),
            }
            for j in range(len(RAW_FEATURE_COLUMNS))
        ],
        key=lambda x: x["importance_mean"],
        reverse=True,
    )

    # 7. PCA Variance Curve, 2D Projection, and Performance With vs Without PCA
    print("[Feature Lab] Computing PCA analysis and With/Without PCA comparison...")
    pca_full = PCA(random_state=RANDOM_SEED)
    pca_full.fit(X_train)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp_95 = int(np.searchsorted(cum_var, 0.95) + 1)
    n_comp_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    original_dim = int(X_train.shape[1])

    pca_curve = []
    for k in range(1, original_dim + 1):
        if k <= 30 or k % 5 == 0 or k in (n_comp_90, n_comp_95, original_dim):
            pca_curve.append({
                "components": int(k),
                "individual_variance": round(float(pca_full.explained_variance_ratio_[k - 1]), 5),
                "cumulative_variance": round(float(cum_var[k - 1]), 4),
            })

    # 2D PCA projection of validation points
    X_val_2d = pca_full.transform(X_val)[:, :2]
    proj_idx = np.sort(rng.choice(len(val_df), size=min(1200, len(val_df)), replace=False))
    pca_projection = [
        {
            "pc1": round(float(X_val_2d[i, 0]), 4),
            "pc2": round(float(X_val_2d[i, 1]), 4),
            "damage_occurred": int(y_val[i]),
            "event_type": str(val_df.iloc[i]["EVENT_TYPE"]),
            "state": str(val_df.iloc[i]["STATE"]),
        }
        for i in proj_idx
    ]

    # Performance comparison: Original Features vs PCA (95% variance)
    pca_95 = PCA(n_components=n_comp_95, random_state=RANDOM_SEED)
    X_train_pca = pca_95.fit_transform(X_train)
    X_val_pca = pca_95.transform(X_val)
    retained_var_95 = round(float(np.sum(pca_95.explained_variance_ratio_)), 4)

    pca_comparison = []
    bench_models = [
        ("Logistic Regression", lambda: LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_SEED)),
        ("KNN (k=15)", lambda: KNeighborsClassifier(n_neighbors=15, n_jobs=-1)),
        ("Random Forest", lambda: RandomForestClassifier(n_estimators=100, max_depth=18, min_samples_leaf=5, random_state=RANDOM_SEED, n_jobs=-1)),
        ("MLP Neural Network", lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=30, early_stopping=True, random_state=RANDOM_SEED)),
    ]
    for m_name, m_factory in bench_models:
        t0 = time.perf_counter()
        m_orig = m_factory().fit(X_train, y_train)
        orig_time = round(time.perf_counter() - t0, 3)
        orig_score = m_orig.predict_proba(X_val)[:, 1]
        orig_metrics = compute_classification_metrics(y_val, m_orig.predict(X_val), orig_score)

        t0 = time.perf_counter()
        m_pca = m_factory().fit(X_train_pca, y_train)
        pca_time = round(time.perf_counter() - t0, 3)
        pca_score = m_pca.predict_proba(X_val_pca)[:, 1]
        pca_metrics = compute_classification_metrics(y_val, m_pca.predict(X_val_pca), pca_score)

        pca_comparison.append({
            "model": m_name,
            "original_dim": original_dim,
            "pca_dim": n_comp_95,
            "original_f1": orig_metrics["f1_score"],
            "pca_f1": pca_metrics["f1_score"],
            "original_roc_auc": orig_metrics["roc_auc"],
            "pca_roc_auc": pca_metrics["roc_auc"],
            "original_accuracy": orig_metrics["accuracy"],
            "pca_accuracy": pca_metrics["accuracy"],
            "original_time_sec": orig_time,
            "pca_time_sec": pca_time,
        })

    # Combine top 20 importance comparison table (normalizing scores 0..1 for side-by-side radar/bar comparison)
    mi_map = {d["feature"]: d["mutual_info"] for d in mi_list}
    corr_map = {d["feature"]: d["abs_r"] for d in corrs_sorted}
    l1_map = {d["feature"]: d["abs_l1_coef"] for d in l1_ranked}
    rf_map = {d["feature"]: d["gini_importance"] for d in rf_imp}

    max_mi = max(mi_map.values()) or 1.0
    max_corr = max(corr_map.values()) or 1.0
    max_l1 = max(l1_map.values()) or 1.0
    max_rf = max(rf_map.values()) or 1.0

    combined_ranking = []
    for fname in feature_names:
        norm_mi = mi_map.get(fname, 0.0) / max_mi
        norm_corr = corr_map.get(fname, 0.0) / max_corr
        norm_l1 = l1_map.get(fname, 0.0) / max_l1
        norm_rf = rf_map.get(fname, 0.0) / max_rf
        composite = (norm_mi + norm_corr + norm_l1 + norm_rf) / 4.0
        combined_ranking.append({
            "feature": fname,
            "mutual_info": mi_map.get(fname, 0.0),
            "abs_correlation": corr_map.get(fname, 0.0),
            "l1_coef": l1_map.get(fname, 0.0),
            "rf_gini": rf_map.get(fname, 0.0),
            "in_forward_12": fname in fwd_selected,
            "in_backward_12": fname in bwd_selected,
            "composite_score": round(composite, 4),
        })
    combined_ranking.sort(key=lambda x: x["composite_score"], reverse=True)

    report = {
        "feature_space": {
            "raw_input_count": len(RAW_FEATURE_COLUMNS),
            "encoded_feature_count": original_dim,
            "l1_nonzero_count": l1_nonzero_count,
        },
        "correlation_top20": corrs_sorted[:20],
        "mutual_information_top20": mi_list[:20],
        "embedded_l1_top20": l1_ranked[:20],
        "embedded_rf_top20": rf_imp[:20],
        "forward_selection": {
            "candidate_pool_size": 25,
            "selected_count": len(fwd_selected),
            "cv_strategy": "GroupKFold(3) on 6,000-row train subset",
            "runtime_sec": fwd_time,
            "selected_features": fwd_selected,
        },
        "backward_selection": {
            "candidate_pool_size": 25,
            "selected_count": len(bwd_selected),
            "cv_strategy": "GroupKFold(3) on 6,000-row train subset",
            "runtime_sec": bwd_time,
            "selected_features": bwd_selected,
        },
        "permutation_importance": perm_list,
        "combined_top25": combined_ranking[:25],
        "pca": {
            "original_dimensions": original_dim,
            "components_90_var": n_comp_90,
            "components_95_var": n_comp_95,
            "retained_variance_at_95_target": retained_var_95,
            "compression_ratio_pct": round((1.0 - n_comp_95 / original_dim) * 100.0, 1),
            "variance_curve": pca_curve,
            "projection_2d": pca_projection,
            "with_vs_without_pca": pca_comparison,
        },
    }

    with open(REPORTS_DIR / "feature_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    pd.DataFrame(combined_ranking[:50]).to_csv(EXPORTS_DIR / "feature_importance.csv", index=False)
    pd.DataFrame(pca_comparison).to_csv(EXPORTS_DIR / "pca_comparison.csv", index=False)
    return report


if __name__ == "__main__":
    rep = run_feature_analysis()
    print("PCA summary:", json.dumps({
        "orig": rep["pca"]["original_dimensions"],
        "comp95": rep["pca"]["components_95_var"],
        "retained": rep["pca"]["retained_variance_at_95_target"],
    }, indent=2))
