"""Phase 1: Dataset audit, schema verification, and exploratory data atlas computations."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from backend.config import (
    COLUMN_DESCRIPTIONS,
    EXPORTS_DIR,
    MONTH_ORDER,
    REPORTS_DIR,
    RANDOM_SEED,
    ensure_directories,
    resolve_dataset_path,
)
from backend.ml.preprocessing import (
    compute_duration_hours,
    compute_file_sha256,
    load_raw_dataset,
    prepare_supervised_targets,
)


def run_dataset_audit() -> dict:
    """Inspect all 51 columns, verify NOAA 2024 statistics, and save audit/atlas JSON & CSV."""
    ensure_directories()
    csv_path = resolve_dataset_path()
    checksum = compute_file_sha256(csv_path)
    raw_df = load_raw_dataset(csv_path)
    df = prepare_supervised_targets(raw_df)
    df["DURATION_HOURS"] = compute_duration_hours(df)

    total_records = int(len(df))
    total_columns = int(df.shape[1] - 4)  # excluding 4 derived columns added above
    duplicate_rows = int(raw_df.duplicated().sum())
    unique_event_types = int(df["EVENT_TYPE"].nunique(dropna=True))
    unique_episodes = int(df["EPISODE_ID"].nunique(dropna=True))
    unique_states = int(df["STATE"].nunique(dropna=True))

    known_mask = df["DAMAGE_PROPERTY_USD"].notna()
    pos_mask = df["DAMAGE_PROPERTY_USD"] > 0
    zero_mask = df["DAMAGE_PROPERTY_USD"] == 0
    miss_mask = df["DAMAGE_PROPERTY_USD"].isna()

    known_count = int(known_mask.sum())
    pos_count = int(pos_mask.sum())
    zero_count = int(zero_mask.sum())
    miss_count = int(miss_mask.sum())

    pos_vals = df.loc[pos_mask, "DAMAGE_PROPERTY_USD"]
    damage_summary = {
        "total_reported_usd": float(pos_vals.sum()),
        "mean_positive_usd": float(pos_vals.mean()),
        "median_positive_usd": float(pos_vals.median()),
        "min_positive_usd": float(pos_vals.min()),
        "max_positive_usd": float(pos_vals.max()),
        "p90_positive_usd": float(pos_vals.quantile(0.90)),
        "p99_positive_usd": float(pos_vals.quantile(0.99)),
    }

    # Per-column audit across all 51 original columns
    column_audit = []
    for col in raw_df.columns:
        null_cnt = int(raw_df[col].isna().sum())
        uniq_cnt = int(raw_df[col].nunique(dropna=True))
        samples = [str(v)[:60] for v in raw_df[col].dropna().unique()[:4]]
        column_audit.append({
            "column": col,
            "dtype": str(raw_df[col].dtype),
            "missing_count": null_cnt,
            "missing_pct": round(null_cnt / total_records * 100.0, 2),
            "non_null_count": total_records - null_cnt,
            "unique_count": uniq_cnt,
            "description": COLUMN_DESCRIPTIONS.get(col, ""),
            "sample_values": samples,
        })

    # Event type distribution
    event_stats = []
    for etype, grp in df.groupby("EVENT_TYPE"):
        pos_g = grp["DAMAGE_PROPERTY_USD"] > 0
        zero_g = grp["DAMAGE_PROPERTY_USD"] == 0
        miss_g = grp["DAMAGE_PROPERTY_USD"].isna()
        known_g = int((pos_g | zero_g).sum())
        pos_cnt_g = int(pos_g.sum())
        event_stats.append({
            "event_type": etype,
            "total": int(len(grp)),
            "positive_damage": pos_cnt_g,
            "zero_damage": int(zero_g.sum()),
            "unknown_damage": int(miss_g.sum()),
            "positive_rate_known": round(pos_cnt_g / known_g, 4) if known_g > 0 else None,
            "total_damage_usd": float(grp.loc[pos_g, "DAMAGE_PROPERTY_USD"].sum()),
            "median_positive_usd": float(grp.loc[pos_g, "DAMAGE_PROPERTY_USD"].median()) if pos_cnt_g > 0 else None,
        })
    event_stats.sort(key=lambda x: x["total"], reverse=True)

    # State distribution
    state_stats = []
    for state, grp in df.groupby("STATE"):
        pos_g = grp["DAMAGE_PROPERTY_USD"] > 0
        zero_g = grp["DAMAGE_PROPERTY_USD"] == 0
        miss_g = grp["DAMAGE_PROPERTY_USD"].isna()
        state_stats.append({
            "state": state,
            "total": int(len(grp)),
            "positive_damage": int(pos_g.sum()),
            "zero_damage": int(zero_g.sum()),
            "unknown_damage": int(miss_g.sum()),
            "total_damage_usd": float(grp.loc[pos_g, "DAMAGE_PROPERTY_USD"].sum()),
        })
    state_stats.sort(key=lambda x: x["total"], reverse=True)

    # Monthly distribution in calendar order
    monthly_stats = []
    for month in MONTH_ORDER:
        grp = df[df["MONTH_NAME"] == month]
        pos_g = grp["DAMAGE_PROPERTY_USD"] > 0
        zero_g = grp["DAMAGE_PROPERTY_USD"] == 0
        miss_g = grp["DAMAGE_PROPERTY_USD"].isna()
        monthly_stats.append({
            "month": month,
            "short_month": month[:3],
            "total": int(len(grp)),
            "positive_damage": int(pos_g.sum()),
            "zero_damage": int(zero_g.sum()),
            "unknown_damage": int(miss_g.sum()),
            "total_damage_usd": float(grp.loc[pos_g, "DAMAGE_PROPERTY_USD"].sum()),
        })

    # Positive property damage log-USD histogram buckets
    bins = [0, 1_000, 5_000, 10_000, 25_000, 100_000, 500_000, 1_000_000, 10_000_000, 1e12]
    labels = [
        "< $1K", "$1K-$5K", "$5K-$10K", "$10K-$25K", "$25K-$100K",
        "$100K-$500K", "$500K-$1M", "$1M-$10M", "> $10M"
    ]
    bucket_counts = pd.cut(pos_vals, bins=bins, labels=labels, right=False).value_counts().reindex(labels, fill_value=0)
    damage_buckets = [{"bucket": lbl, "count": int(cnt)} for lbl, cnt in bucket_counts.items()]

    # Numerical feature correlation matrix (pairwise Pearson on non-missing observations)
    corr_df = pd.DataFrame({
        "BEGIN_DAY": pd.to_numeric(df["BEGIN_DAY"], errors="coerce"),
        "BEGIN_TIME": pd.to_numeric(df["BEGIN_TIME"], errors="coerce"),
        "MAGNITUDE": pd.to_numeric(df["MAGNITUDE"], errors="coerce"),
        "BEGIN_LAT": pd.to_numeric(df["BEGIN_LAT"], errors="coerce"),
        "BEGIN_LON": pd.to_numeric(df["BEGIN_LON"], errors="coerce"),
        "DURATION_HRS": df["DURATION_HOURS"],
        "INJURIES_DIR": pd.to_numeric(df["INJURIES_DIRECT"], errors="coerce"),
        "DEATHS_DIR": pd.to_numeric(df["DEATHS_DIRECT"], errors="coerce"),
        "LOG_DMG_USD": np.log1p(df["DAMAGE_PROPERTY_USD"]),
    })
    corr_mat = corr_df.corr(method="pearson").round(3).fillna(0.0)
    correlation_matrix = {
        "features": list(corr_mat.columns),
        "matrix": corr_mat.values.tolist(),
    }

    # Geographical sample (only real observed coordinates, never invented)
    geo_df = df[df["BEGIN_LAT"].notna() & df["BEGIN_LON"].notna()].copy()
    geo_df["damage_status"] = np.where(
        geo_df["DAMAGE_PROPERTY_USD"].isna(), "Unknown",
        np.where(geo_df["DAMAGE_PROPERTY_USD"] > 0, "Positive", "Zero")
    )
    geo_sample = geo_df.sample(n=min(2000, len(geo_df)), random_state=RANDOM_SEED)
    geo_points = [
        {
            "lat": round(float(r["BEGIN_LAT"]), 4),
            "lon": round(float(r["BEGIN_LON"]), 4),
            "event_type": str(r["EVENT_TYPE"]),
            "state": str(r["STATE"]),
            "month": str(r["MONTH_NAME"]),
            "damage_status": str(r["damage_status"]),
            "damage_usd": None if pd.isna(r["DAMAGE_PROPERTY_USD"]) else float(r["DAMAGE_PROPERTY_USD"]),
        }
        for _, r in geo_sample.iterrows()
    ]

    # Preview rows (first 100 clean records)
    preview_cols = [
        "EVENT_ID", "EPISODE_ID", "STATE", "MONTH_NAME", "EVENT_TYPE",
        "BEGIN_DATE_TIME", "MAGNITUDE", "MAGNITUDE_TYPE", "DAMAGE_PROPERTY",
        "DAMAGE_CROPS", "INJURIES_DIRECT", "DEATHS_DIRECT", "BEGIN_LAT", "BEGIN_LON",
    ]
    preview_records = raw_df[preview_cols].head(100).replace({np.nan: None}).to_dict(orient="records")

    # Input metadata options for Prediction Studio
    wind_types = sorted(raw_df["EVENT_TYPE"].unique().tolist())
    states_list = sorted(raw_df["STATE"].dropna().unique().tolist())

    report = {
        "dataset_filename": csv_path.name,
        "dataset_sha256": checksum,
        "summary": {
            "total_records": total_records,
            "total_columns": total_columns,
            "completely_duplicate_rows": duplicate_rows,
            "unique_event_types": unique_event_types,
            "unique_episodes": unique_episodes,
            "unique_states": unique_states,
            "known_damage_entries": known_count,
            "positive_damage_entries": pos_count,
            "explicit_zero_damage_entries": zero_count,
            "missing_damage_entries": miss_count,
            "positive_rate_of_known": round(pos_count / known_count, 4),
            "coordinates_present_count": int(len(geo_df)),
            "coordinates_missing_count": int(total_records - len(geo_df)),
            "damage_summary": damage_summary,
        },
        "column_audit": column_audit,
        "event_type_distribution": event_stats,
        "state_distribution": state_stats,
        "monthly_distribution": monthly_stats,
        "damage_buckets": damage_buckets,
        "correlation_matrix": correlation_matrix,
        "geo_sample": {
            "total_with_coordinates": int(len(geo_df)),
            "sampled_count": len(geo_points),
            "note": "Real observed BEGIN_LAT/BEGIN_LON coordinates only; zone events without coordinates are excluded, never invented.",
            "points": geo_points,
        },
        "preview_rows": preview_records,
        "metadata_options": {
            "event_types": wind_types,
            "states": states_list,
            "months": MONTH_ORDER,
            "magnitude_types": ["NONE", "EG", "MG", "MS", "ES"],
        },
    }

    with open(REPORTS_DIR / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    pd.DataFrame(column_audit).to_csv(EXPORTS_DIR / "dataset_audit.csv", index=False)
    pd.DataFrame(event_stats).to_csv(EXPORTS_DIR / "event_type_distribution.csv", index=False)
    return report


if __name__ == "__main__":
    res = run_dataset_audit()
    print("Dataset Audit Complete:")
    print(json.dumps(res["summary"], indent=2))
