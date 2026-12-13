"""Phase 5: Unsupervised weather event pattern discovery (5 clustering methods)."""
from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.config import EXPORTS_DIR, RANDOM_SEED, REPORTS_DIR, ensure_directories
from backend.ml.preprocessing import (
    RAW_FEATURE_COLUMNS,
    EventFeatureBuilder,
    compute_duration_hours,
    load_raw_dataset,
)

# Strictly exclude supervised targets and outcome columns from clustering
CLUSTERING_NUMERIC_COLS = [
    "month_sin",
    "month_cos",
    "hour_sin",
    "hour_cos",
    "has_coordinates",
    "BEGIN_LAT",
    "BEGIN_LON",
    "has_magnitude",
    "wind_magnitude_knots",
    "hail_magnitude_in",
]


def _build_cluster_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    """Build target-free standardized feature matrix and 2D PCA projection."""
    builder = EventFeatureBuilder()
    feat_df = builder.transform(df[RAW_FEATURE_COLUMNS])

    dur_hrs = compute_duration_hours(df).fillna(0.0).to_numpy()
    dur_log = np.log1p(np.clip(dur_hrs, 0.0, None)).reshape(-1, 1)

    num_mat = feat_df[CLUSTERING_NUMERIC_COLS].to_numpy(dtype=float)
    num_mat = SimpleImputer(strategy="median").fit_transform(num_mat)
    num_full = np.hstack([num_mat, dur_log])
    num_scaled = StandardScaler().fit_transform(num_full)

    # Top 18 event types + Other for clean compact geometry
    top_events = df["EVENT_TYPE"].value_counts().nlargest(18).index.tolist()
    ev_series = df["EVENT_TYPE"].where(df["EVENT_TYPE"].isin(top_events), "Other").to_frame()
    ev_ohe = OneHotEncoder(sparse_output=False).fit_transform(ev_series)
    ev_scaled = StandardScaler().fit_transform(ev_ohe) * 0.6

    X_combined = np.hstack([num_scaled, ev_scaled])
    pca_cluster = PCA(n_components=12, random_state=RANDOM_SEED)
    X_cluster = pca_cluster.fit_transform(X_combined)

    pca_2d = PCA(n_components=2, random_state=RANDOM_SEED)
    X_2d = pca_2d.fit_transform(X_combined)
    explained_2d = float(np.sum(pca_2d.explained_variance_ratio_))
    return X_cluster, X_2d, round(explained_2d, 4)


def _profile_clusters(df_sub: pd.DataFrame, labels: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Compute cluster sizes and interpretable feature profiles."""
    unique_labels = sorted(set(int(l) for l in labels))
    sizes = []
    profiles = []

    for lbl in unique_labels:
        mask = labels == lbl
        sub = df_sub.iloc[mask]
        top_ev = sub["EVENT_TYPE"].value_counts().head(3)
        top_ev_str = ", ".join(f"{k} ({int(v)})" for k, v in top_ev.items())
        top_months = sub["MONTH_NAME"].value_counts().head(2).index.tolist()
        lat_mean = float(sub["BEGIN_LAT"].mean()) if sub["BEGIN_LAT"].notna().any() else None
        lon_mean = float(sub["BEGIN_LON"].mean()) if sub["BEGIN_LON"].notna().any() else None
        mag_mean = float(sub["MAGNITUDE"].mean()) if sub["MAGNITUDE"].notna().any() else None

        name = "Noise / Outliers (-1)" if lbl == -1 else f"Cluster {lbl}"
        sizes.append({
            "cluster": lbl,
            "label": name,
            "count": int(mask.sum()),
            "pct": round(float(mask.sum()) / len(labels) * 100.0, 2),
        })
        profiles.append({
            "cluster": lbl,
            "label": name,
            "count": int(mask.sum()),
            "top_event_types": top_ev_str,
            "peak_months": ", ".join(top_months),
            "mean_lat": round(lat_mean, 2) if lat_mean is not None else None,
            "mean_lon": round(lon_mean, 2) if lon_mean is not None else None,
            "mean_magnitude": round(mag_mean, 2) if mag_mean is not None else None,
            "coord_pct": round(float(sub["BEGIN_LAT"].notna().mean()) * 100.0, 1),
        })
    return sizes, profiles


def _sample_scatter_points(
    X_2d: np.ndarray,
    df_sub: pd.DataFrame,
    labels: np.ndarray,
    max_points: int = 1200,
) -> list[dict]:
    """Return bounded 2D PCA points for interactive Cluster Explorer charts."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = len(labels)
    idx = np.sort(rng.choice(n, size=min(max_points, n), replace=False))
    points = []
    for i in idx:
        points.append({
            "pc1": round(float(X_2d[i, 0]), 4),
            "pc2": round(float(X_2d[i, 1]), 4),
            "cluster": int(labels[i]),
            "event_type": str(df_sub.iloc[i]["EVENT_TYPE"]),
            "state": str(df_sub.iloc[i]["STATE"]),
            "month": str(df_sub.iloc[i]["MONTH_NAME"]),
        })
    return points


def _safe_silhouette(X: np.ndarray, labels: np.ndarray, max_eval: int = 5000) -> float | None:
    """Compute silhouette score safely on non-noise labels with bounded sample size."""
    valid_mask = labels != -1
    X_v = X[valid_mask]
    y_v = labels[valid_mask]
    if len(set(y_v)) < 2 or len(y_v) < 10:
        return None
    if len(y_v) > max_eval:
        rng = np.random.RandomState(RANDOM_SEED)
        idx = rng.choice(len(y_v), size=max_eval, replace=False)
        X_v, y_v = X_v[idx], y_v[idx]
    return round(float(silhouette_score(X_v, y_v)), 4)


def run_clustering_analysis() -> dict:
    """Run all 5 unsupervised clustering methods and save visualization reports."""
    ensure_directories()
    raw_df = load_raw_dataset()
    X_cluster, X_2d, explained_2d = _build_cluster_matrix(raw_df)

    rng = np.random.RandomState(RANDOM_SEED)

    # 1. K-Means Elbow & Silhouette analysis (k=2..10 on 8,000-row sample)
    elbow_idx = np.sort(rng.choice(len(raw_df), size=8000, replace=False))
    X_elbow = X_cluster[elbow_idx]
    elbow_results = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
        lbls = km.fit_predict(X_elbow)
        sil = _safe_silhouette(X_elbow, lbls, max_eval=4000)
        elbow_results.append({
            "k": k,
            "inertia": round(float(km.inertia_), 2),
            "silhouette": sil,
        })

    # Choose optimal k in [4..8] by silhouette for K-Means full run
    best_elbow = max([e for e in elbow_results if 4 <= e["k"] <= 8], key=lambda e: e["silhouette"] or -1.0)
    k_opt = best_elbow["k"]

    methods_output = {}

    # Method 1: K-Means on FULL 69,802 records
    print(f"[Clustering] Running K-Means (k={k_opt}) on full {len(raw_df)} records...")
    t0 = time.perf_counter()
    km_full = KMeans(n_clusters=k_opt, n_init=10, random_state=RANDOM_SEED)
    km_labels = km_full.fit_predict(X_cluster)
    km_sil = _safe_silhouette(X_cluster, km_labels, max_eval=5000)
    km_sizes, km_profiles = _profile_clusters(raw_df, km_labels)
    methods_output["kmeans"] = {
        "key": "kmeans",
        "name": f"K-Means (k={k_opt})",
        "sample_count": int(len(raw_df)),
        "is_subset": False,
        "n_clusters": int(k_opt),
        "noise_count": 0,
        "silhouette_score": km_sil,
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "notes": f"Full-dataset centroid partitioning with k={k_opt} selected via silhouette-guided elbow analysis.",
        "cluster_sizes": km_sizes,
        "cluster_profiles": km_profiles,
        "pca_points": _sample_scatter_points(X_2d, raw_df, km_labels, max_points=1200),
    }

    # Method 2: DBSCAN on 6,000-row subset (memory safe)
    print("[Clustering] Running DBSCAN on 6,000-row reproducible subset...")
    db_idx = np.sort(rng.choice(len(raw_df), size=6000, replace=False))
    X_db = X_cluster[db_idx]
    df_db = raw_df.iloc[db_idx].reset_index(drop=True)
    t0 = time.perf_counter()
    best_db = None
    for eps_val in (1.4, 1.8, 2.2):
        db = DBSCAN(eps=eps_val, min_samples=18)
        lbls = db.fit_predict(X_db)
        n_cl = len(set(lbls) - {-1})
        noise_cnt = int(np.sum(lbls == -1))
        if n_cl >= 3 and noise_cnt < len(lbls) * 0.45:
            best_db = (eps_val, lbls, n_cl, noise_cnt)
            break
    if best_db is None:
        eps_val = 1.8
        lbls = DBSCAN(eps=eps_val, min_samples=18).fit_predict(X_db)
        best_db = (eps_val, lbls, len(set(lbls) - {-1}), int(np.sum(lbls == -1)))
    eps_val, db_labels, db_n_cl, db_noise = best_db
    db_sil = _safe_silhouette(X_db, db_labels)
    db_sizes, db_profiles = _profile_clusters(df_db, db_labels)
    methods_output["dbscan"] = {
        "key": "dbscan",
        "name": f"DBSCAN (eps={eps_val})",
        "sample_count": int(len(df_db)),
        "is_subset": True,
        "n_clusters": int(db_n_cl),
        "noise_count": int(db_noise),
        "silhouette_score": db_sil,
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "notes": f"Density-based clustering on 6,000-row subset (min_samples=18, eps={eps_val}); identifies {db_noise} noise/outlier points.",
        "cluster_sizes": db_sizes,
        "cluster_profiles": db_profiles,
        "pca_points": _sample_scatter_points(X_2d[db_idx], df_db, db_labels, max_points=1200),
    }

    # Method 3: Spectral Clustering on 2,000-row subset
    print("[Clustering] Running Spectral Clustering on 2,000-row reproducible subset...")
    sp_idx = np.sort(rng.choice(len(raw_df), size=2000, replace=False))
    X_sp = X_cluster[sp_idx]
    df_sp = raw_df.iloc[sp_idx].reset_index(drop=True)
    t0 = time.perf_counter()
    sp = SpectralClustering(
        n_clusters=k_opt,
        affinity="nearest_neighbors",
        n_neighbors=15,
        random_state=RANDOM_SEED,
    )
    sp_labels = sp.fit_predict(X_sp)
    sp_sil = _safe_silhouette(X_sp, sp_labels)
    sp_sizes, sp_profiles = _profile_clusters(df_sp, sp_labels)
    methods_output["spectral"] = {
        "key": "spectral",
        "name": f"Spectral Clustering (k={k_opt})",
        "sample_count": int(len(df_sp)),
        "is_subset": True,
        "n_clusters": int(k_opt),
        "noise_count": 0,
        "silhouette_score": sp_sil,
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "notes": "Graph Laplacian k-NN affinity clustering on a 2,000-row bounded subset to stay within 8 GB RAM.",
        "cluster_sizes": sp_sizes,
        "cluster_profiles": sp_profiles,
        "pca_points": _sample_scatter_points(X_2d[sp_idx], df_sp, sp_labels, max_points=1200),
    }

    # Method 4 & 5: Hierarchical (Ward & Complete) on 2,500-row subset
    hc_idx = np.sort(rng.choice(len(raw_df), size=2500, replace=False))
    X_hc = X_cluster[hc_idx]
    df_hc = raw_df.iloc[hc_idx].reset_index(drop=True)

    for key, title, linkage_mode in [
        ("ward", f"Ward Agglomerative (k={k_opt})", "ward"),
        ("complete", f"Complete-Linkage Hierarchical (k={k_opt})", "complete"),
    ]:
        print(f"[Clustering] Running {title} on 2,500-row subset...")
        t0 = time.perf_counter()
        agg = AgglomerativeClustering(n_clusters=k_opt, linkage=linkage_mode)
        hc_labels = agg.fit_predict(X_hc)
        hc_sil = _safe_silhouette(X_hc, hc_labels)
        hc_sizes, hc_profiles = _profile_clusters(df_hc, hc_labels)
        methods_output[key] = {
            "key": key,
            "name": title,
            "sample_count": int(len(df_hc)),
            "is_subset": True,
            "n_clusters": int(k_opt),
            "noise_count": 0,
            "silhouette_score": hc_sil,
            "runtime_sec": round(time.perf_counter() - t0, 3),
            "notes": f"Agglomerative clustering ({linkage_mode} linkage) on a 2,500-row bounded subset.",
            "cluster_sizes": hc_sizes,
            "cluster_profiles": hc_profiles,
            "pca_points": _sample_scatter_points(X_2d[hc_idx], df_hc, hc_labels, max_points=1200),
        }

    # Bounded Ward dendrogram on 60-row stratified sample (clean SVG/chart coordinates)
    dendro_idx = np.sort(rng.choice(len(raw_df), size=60, replace=False))
    Z = linkage(X_cluster[dendro_idx], method="ward")
    ddata = dendrogram(Z, no_plot=True)
    dendrogram_payload = {
        "sample_count": 60,
        "linkage": "ward",
        "icoord": [[round(float(v), 2) for v in seg] for seg in ddata["icoord"]],
        "dcoord": [[round(float(v), 3) for v in seg] for seg in ddata["dcoord"]],
        "leaves_labels": [
            f"{raw_df.iloc[dendro_idx[i]]['EVENT_TYPE'][:14]} ({raw_df.iloc[dendro_idx[i]]['STATE'][:2]})"
            for i in ddata["leaves"]
        ],
    }

    silhouette_comparison = [
        {
            "method": m["name"],
            "key": m["key"],
            "silhouette": m["silhouette_score"],
            "n_clusters": m["n_clusters"],
            "sample_count": m["sample_count"],
            "noise_count": m["noise_count"],
            "runtime_sec": m["runtime_sec"],
        }
        for m in methods_output.values()
    ]

    report = {
        "disclaimer": (
            "Unsupervised clusters reflect statistical similarity in event timing, geography, duration, "
            "magnitude, and hazard type without using property-damage targets. They are discovered data "
            "patterns, not verified meteorological classifications."
        ),
        "pca_2d_explained_variance": explained_2d,
        "elbow_analysis": elbow_results,
        "selected_k": int(k_opt),
        "silhouette_comparison": silhouette_comparison,
        "methods": methods_output,
        "dendrogram": dendrogram_payload,
    }

    with open(REPORTS_DIR / "clustering_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    pd.DataFrame(silhouette_comparison).to_csv(EXPORTS_DIR / "clustering_summary.csv", index=False)
    return report


if __name__ == "__main__":
    rep = run_clustering_analysis()
    print("Clustering complete:", json.dumps(rep["silhouette_comparison"], indent=2))
