"""Build real NOAA 2024 state aggregates, storm coordinates, and episode progression arcs for the 3D USA map."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from backend.config import MONTH_ORDER, MONTH_TO_NUM, RANDOM_SEED, REPORTS_DIR, ensure_directories
from backend.ml.preprocessing import load_raw_dataset, prepare_supervised_targets

# Standard 50 US states + DC (matching us-atlas/states-10m.json uppercase names)
US_STATES_MAP = {
    "ALABAMA": "AL", "ALASKA": "AK", "ARIZONA": "AZ", "ARKANSAS": "AR",
    "CALIFORNIA": "CA", "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE",
    "DISTRICT OF COLUMBIA": "DC", "FLORIDA": "FL", "GEORGIA": "GA", "HAWAII": "HI",
    "IDAHO": "ID", "ILLINOIS": "IL", "INDIANA": "IN", "IOWA": "IA",
    "KANSAS": "KS", "KENTUCKY": "KY", "LOUISIANA": "LA", "MAINE": "ME",
    "MARYLAND": "MD", "MASSACHUSETTS": "MA", "MICHIGAN": "MI", "MINNESOTA": "MN",
    "MISSISSIPPI": "MS", "MISSOURI": "MO", "MONTANA": "MT", "NEBRASKA": "NE",
    "NEVADA": "NV", "NEW HAMPSHIRE": "NH", "NEW JERSEY": "NJ", "NEW MEXICO": "NM",
    "NEW YORK": "NY", "NORTH CAROLINA": "NC", "NORTH DAKOTA": "ND", "OHIO": "OH",
    "OKLAHOMA": "OK", "OREGON": "OR", "PENNSYLVANIA": "PA", "RHODE ISLAND": "RI",
    "SOUTH CAROLINA": "SC", "SOUTH DAKOTA": "SD", "TENNESSEE": "TN", "TEXAS": "TX",
    "UTAH": "UT", "VERMONT": "VT", "VIRGINIA": "VA", "WASHINGTON": "WA",
    "WEST VIRGINIA": "WV", "WISCONSIN": "WI", "WYOMING": "WY",
}


def _hazard_bucket(event_type: str) -> str:
    ev = event_type.lower()
    if "tornado" in ev:
        return "Tornado"
    if "hail" in ev:
        return "Hail"
    if "wind" in ev:
        return "Thunderstorm Wind"
    if "flash flood" in ev:
        return "Flash Flood"
    if "flood" in ev or "rain" in ev:
        return "Flood / Rain"
    if any(k in ev for k in ("winter", "snow", "ice", "blizzard", "cold", "freeze", "frost", "sleet")):
        return "Winter / Cold"
    return "Other"


def build_usa_3d_payload() -> dict:
    """Create compact 3D USA map JSON from real NOAA 2024 records only."""
    ensure_directories()
    raw_df = load_raw_dataset()
    df = prepare_supervised_targets(raw_df)
    df["HAZARD_BUCKET"] = df["EVENT_TYPE"].astype(str).map(_hazard_bucket)
    df["MONTH_NUM"] = df["MONTH_NAME"].map(MONTH_TO_NUM).fillna(0).astype(int)

    # 1. Per-state summary for all 50 states + DC, plus marine/territory tally
    states_data = {}
    non_continental_zones = []

    for state_name, grp in df.groupby("STATE"):
        clean_name = str(state_name).strip().upper()
        pos_mask = grp["DAMAGE_PROPERTY_USD"] > 0
        zero_mask = grp["DAMAGE_PROPERTY_USD"] == 0
        miss_mask = grp["DAMAGE_PROPERTY_USD"].isna()
        known_cnt = int((pos_mask | zero_mask).sum())
        pos_cnt = int(pos_mask.sum())
        total_usd = float(grp.loc[pos_mask, "DAMAGE_PROPERTY_USD"].sum())

        top_hazards = [
            {"name": str(k), "count": int(v)}
            for k, v in grp["EVENT_TYPE"].value_counts().head(4).items()
        ]

        entry = {
            "state": clean_name,
            "abbr": US_STATES_MAP.get(clean_name, clean_name[:2]),
            "total_events": int(len(grp)),
            "positive_damage": pos_cnt,
            "zero_damage": int(zero_mask.sum()),
            "unknown_damage": int(miss_mask.sum()),
            "positive_rate": round(pos_cnt / known_cnt, 4) if known_cnt > 0 else 0.0,
            "total_damage_usd": round(total_usd, 2),
            "top_hazards": top_hazards,
        }

        if clean_name in US_STATES_MAP:
            states_data[clean_name] = entry
        else:
            non_continental_zones.append(entry)

    non_continental_zones.sort(key=lambda x: x["total_events"], reverse=True)

    # 2. Real observed coordinates within US states (never invent missing coordinates)
    geo_df = df[
        df["BEGIN_LAT"].notna()
        & df["BEGIN_LON"].notna()
        & df["STATE"].str.upper().isin(US_STATES_MAP.keys())
    ].copy()

    # Keep all $1M+ major damage events + stratified sample across remaining geo events up to ~3,200 points
    major_mask = geo_df["DAMAGE_PROPERTY_USD"].fillna(0) >= 1_000_000
    major_df = geo_df[major_mask]
    rest_df = geo_df[~major_mask]
    n_rest = max(0, 3200 - len(major_df))
    rest_sample = rest_df.sample(n=min(n_rest, len(rest_df)), random_state=RANDOM_SEED)
    pts_df = pd.concat([major_df, rest_sample], ignore_index=True)

    storm_points = []
    for _, r in pts_df.iterrows():
        dmg = None if pd.isna(r["DAMAGE_PROPERTY_USD"]) else float(r["DAMAGE_PROPERTY_USD"])
        storm_points.append({
            "lat": round(float(r["BEGIN_LAT"]), 3),
            "lon": round(float(r["BEGIN_LON"]), 3),
            "ev": str(r["EVENT_TYPE"]),
            "hz": str(r["HAZARD_BUCKET"]),
            "st": US_STATES_MAP[str(r["STATE"]).strip().upper()],
            "m": int(r["MONTH_NUM"]),
            "mag": None if pd.isna(r["MAGNITUDE"]) else round(float(r["MAGNITUDE"]), 2),
            "usd": dmg,
        })

    # 3. Real multi-point NOAA Episode progression arcs (chronological BEGIN_DATE_TIME within same EPISODE_ID)
    # NOAA episodes are typically scoped per WFO/State; pick high-impact episodes spanning >= 0.45 deg
    geo_df["BEGIN_DT"] = pd.to_datetime(geo_df["BEGIN_DATE_TIME"], format="%d-%b-%y %H:%M:%S", errors="coerce")
    ep_summary = (
        geo_df.groupby("EPISODE_ID")
        .agg(
            n_events=("EVENT_ID", "count"),
            total_usd=("DAMAGE_PROPERTY_USD", "sum"),
            month_num=("MONTH_NUM", "first"),
            top_hazard=("HAZARD_BUCKET", lambda s: s.value_counts().index[0]),
            lat_span=("BEGIN_LAT", lambda s: float(s.max() - s.min())),
            lon_span=("BEGIN_LON", lambda s: float(s.max() - s.min())),
        )
        .reset_index()
    )
    ep_summary["geo_span"] = np.hypot(ep_summary["lat_span"], ep_summary["lon_span"])
    top_eps = ep_summary[
        (ep_summary["n_events"] >= 5) & (ep_summary["geo_span"] >= 0.5)
    ].sort_values(["total_usd", "n_events"], ascending=False).head(50)

    episode_arcs = []
    for _, ep_row in top_eps.iterrows():
        ep_id = int(ep_row["EPISODE_ID"])
        sub = geo_df[geo_df["EPISODE_ID"] == ep_id].sort_values("BEGIN_DT")
        start = sub.iloc[0]
        end = sub.iloc[-1]
        d_deg = float(np.hypot(end["BEGIN_LAT"] - start["BEGIN_LAT"], end["BEGIN_LON"] - start["BEGIN_LON"]))
        if d_deg < 0.45:
            dists = np.hypot(sub["BEGIN_LAT"] - start["BEGIN_LAT"], sub["BEGIN_LON"] - start["BEGIN_LON"])
            end = sub.loc[dists.idxmax()]
            d_deg = float(dists.max())
        if d_deg >= 0.45:
            episode_arcs.append({
                "episode_id": ep_id,
                "from_lat": round(float(start["BEGIN_LAT"]), 3),
                "from_lon": round(float(start["BEGIN_LON"]), 3),
                "to_lat": round(float(end["BEGIN_LAT"]), 3),
                "to_lon": round(float(end["BEGIN_LON"]), 3),
                "from_state": US_STATES_MAP.get(str(start["STATE"]).strip().upper(), ""),
                "to_state": US_STATES_MAP.get(str(end["STATE"]).strip().upper(), ""),
                "hazard": str(ep_row["top_hazard"]),
                "month": int(ep_row["month_num"]),
                "events": int(ep_row["n_events"]),
                "total_usd": round(float(ep_row["total_usd"]), 2),
            })

    payload = {
        "months": MONTH_ORDER,
        "total_geo_events_us": int(len(geo_df)),
        "sampled_points_count": len(storm_points),
        "major_1m_plus_count": int(len(major_df)),
        "note": "Only real observed NOAA BEGIN_LAT/BEGIN_LON coordinates are plotted; missing zone coordinates are never fabricated.",
        "states": states_data,
        "non_continental_zones": non_continental_zones,
        "points": storm_points,
        "episode_arcs": episode_arcs,
    }

    with open(REPORTS_DIR / "usa_3d_map.json", "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return payload


if __name__ == "__main__":
    p = build_usa_3d_payload()
    print(
        f"3D USA payload ready: {len(p['states'])} states, "
        f"{p['sampled_points_count']} storm spikes ({p['major_1m_plus_count']} >= $1M), "
        f"{len(p['episode_arcs'])} real episode storm arcs, "
        f"{len(p['non_continental_zones'])} marine/territory zones."
    )
