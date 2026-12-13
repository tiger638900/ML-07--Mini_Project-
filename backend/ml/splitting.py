"""Leakage-safe episode-grouped Train/Validation/Test data splitting."""
from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from backend.config import MODELS_DIR, RANDOM_SEED, REPORTS_DIR, ensure_directories
from backend.ml.preprocessing import (
    RAW_FEATURE_COLUMNS,
    load_raw_dataset,
    prepare_supervised_targets,
)


def create_or_load_splits(force_recompute: bool = False) -> dict:
    """Create reproducible ~60/20/20 episode-grouped splits for classification and regression."""
    ensure_directories()
    split_artifact_path = MODELS_DIR / "split_indices.joblib"
    manifest_path = REPORTS_DIR / "split_manifest.json"

    if not force_recompute and split_artifact_path.exists() and manifest_path.exists():
        return joblib.load(split_artifact_path)

    raw_df = load_raw_dataset()
    df = prepare_supervised_targets(raw_df)

    # Work on known property-damage rows (positive or explicit zero)
    known_df = df[df["DAMAGE_PROPERTY_USD"].notna()].copy()

    # Summarize each episode so stratification preserves positive-damage prevalence
    ep_stats = (
        known_df.groupby("EPISODE_ID")
        .agg(
            n_rows=("EVENT_ID", "count"),
            pos_rate=("PROPERTY_DAMAGE_OCCURRED", "mean"),
        )
        .reset_index()
    )
    ep_stats["has_pos"] = (ep_stats["pos_rate"] > 0).astype(int)
    ep_stats["size_bin"] = pd.qcut(
        ep_stats["n_rows"].rank(method="first"), q=4, labels=[0, 1, 2, 3]
    ).astype(int)
    ep_stats["strata"] = ep_stats["has_pos"].astype(str) + "_" + ep_stats["size_bin"].astype(str)

    # First split: 60% train episodes, 40% temp (val + test) episodes
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=RANDOM_SEED)
    train_ep_idx, temp_ep_idx = next(sss1.split(ep_stats, ep_stats["strata"]))
    train_eps = set(ep_stats.iloc[train_ep_idx]["EPISODE_ID"].tolist())
    temp_ep_df = ep_stats.iloc[temp_ep_idx].reset_index(drop=True)

    # Second split: 50/50 of temp -> 20% val, 20% test episodes
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=RANDOM_SEED)
    val_ep_idx, test_ep_idx = next(sss2.split(temp_ep_df, temp_ep_df["strata"]))
    val_eps = set(temp_ep_df.iloc[val_ep_idx]["EPISODE_ID"].tolist())
    test_eps = set(temp_ep_df.iloc[test_ep_idx]["EPISODE_ID"].tolist())

    # Strict episode disjointness verification
    assert len(train_eps & val_eps) == 0, "Episode leakage between train and val!"
    assert len(train_eps & test_eps) == 0, "Episode leakage between train and test!"
    assert len(val_eps & test_eps) == 0, "Episode leakage between val and test!"

    train_idx = known_df.index[known_df["EPISODE_ID"].isin(train_eps)].to_numpy()
    val_idx = known_df.index[known_df["EPISODE_ID"].isin(val_eps)].to_numpy()
    test_idx = known_df.index[known_df["EPISODE_ID"].isin(test_eps)].to_numpy()

    # Regression subsets (strictly positive damage, preserving exact same episode boundaries)
    pos_df = known_df[known_df["DAMAGE_PROPERTY_USD"] > 0]
    reg_train_idx = pos_df.index[pos_df["EPISODE_ID"].isin(train_eps)].to_numpy()
    reg_val_idx = pos_df.index[pos_df["EPISODE_ID"].isin(val_eps)].to_numpy()
    reg_test_idx = pos_df.index[pos_df["EPISODE_ID"].isin(test_eps)].to_numpy()

    def _split_summary(sub_df: pd.DataFrame) -> dict:
        pos_cnt = int((sub_df["DAMAGE_PROPERTY_USD"] > 0).sum())
        zero_cnt = int((sub_df["DAMAGE_PROPERTY_USD"] == 0).sum())
        return {
            "rows": int(len(sub_df)),
            "episodes": int(sub_df["EPISODE_ID"].nunique()),
            "positive_rows": pos_cnt,
            "zero_rows": zero_cnt,
            "positive_rate": round(pos_cnt / len(sub_df), 4) if len(sub_df) else 0.0,
        }

    manifest = {
        "random_seed": RANDOM_SEED,
        "grouping_column": "EPISODE_ID",
        "excluded_unknown_damage_rows": int(df["DAMAGE_PROPERTY_USD"].isna().sum()),
        "classification_total_rows": int(len(known_df)),
        "classification": {
            "train": _split_summary(known_df.loc[train_idx]),
            "val": _split_summary(known_df.loc[val_idx]),
            "test": _split_summary(known_df.loc[test_idx]),
        },
        "regression_total_rows": int(len(pos_df)),
        "regression": {
            "train": {
                "rows": int(len(reg_train_idx)),
                "episodes": int(pos_df.loc[reg_train_idx, "EPISODE_ID"].nunique()),
                "median_usd": float(pos_df.loc[reg_train_idx, "DAMAGE_PROPERTY_USD"].median()),
            },
            "val": {
                "rows": int(len(reg_val_idx)),
                "episodes": int(pos_df.loc[reg_val_idx, "EPISODE_ID"].nunique()),
                "median_usd": float(pos_df.loc[reg_val_idx, "DAMAGE_PROPERTY_USD"].median()),
            },
            "test": {
                "rows": int(len(reg_test_idx)),
                "episodes": int(pos_df.loc[reg_test_idx, "EPISODE_ID"].nunique()),
                "median_usd": float(pos_df.loc[reg_test_idx, "DAMAGE_PROPERTY_USD"].median()),
            },
        },
        "episode_overlap_checks": {
            "train_val_overlap": 0,
            "train_test_overlap": 0,
            "val_test_overlap": 0,
        },
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Save development reference events (Train + Val only) for Prediction Studio similarity lookup
    dev_idx = np.concatenate([train_idx, val_idx])
    dev_cols = ["EVENT_ID", "EPISODE_ID"] + RAW_FEATURE_COLUMNS + [
        "BEGIN_DATE_TIME", "DAMAGE_PROPERTY", "DAMAGE_PROPERTY_USD", "PROPERTY_DAMAGE_OCCURRED"
    ]
    dev_ref_df = df.loc[dev_idx, dev_cols].reset_index(drop=True)
    joblib.dump(dev_ref_df, MODELS_DIR / "dev_reference_events.joblib")

    split_data = {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "reg_train_idx": reg_train_idx,
        "reg_val_idx": reg_val_idx,
        "reg_test_idx": reg_test_idx,
        "train_episodes": sorted(train_eps),
        "val_episodes": sorted(val_eps),
        "test_episodes": sorted(test_eps),
        "manifest": manifest,
    }
    joblib.dump(split_data, split_artifact_path)
    return split_data


if __name__ == "__main__":
    splits = create_or_load_splits(force_recompute=True)
    print(json.dumps(splits["manifest"], indent=2))
