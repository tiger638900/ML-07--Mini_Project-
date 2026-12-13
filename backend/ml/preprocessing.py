"""Reproducible data loading, damage parsing, and feature preprocessing for STORMVAULT."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from backend.config import (
    EXPECTED_COLUMNS,
    HAIL_EVENT_TYPES,
    MONTH_TO_NUM,
    WIND_EVENT_TYPES,
    resolve_dataset_path,
)

RAW_FEATURE_COLUMNS = [
    "EVENT_TYPE",
    "STATE",
    "MONTH_NAME",
    "BEGIN_TIME",
    "MAGNITUDE",
    "MAGNITUDE_TYPE",
    "BEGIN_LAT",
    "BEGIN_LON",
]

ENGINEERED_NUMERIC_COLUMNS = [
    "month_num",
    "month_sin",
    "month_cos",
    "begin_hour_float",
    "hour_sin",
    "hour_cos",
    "has_coordinates",
    "BEGIN_LAT",
    "BEGIN_LON",
    "has_magnitude",
    "is_wind_event",
    "is_hail_event",
    "wind_magnitude_knots",
    "hail_magnitude_in",
]

ENGINEERED_CATEGORICAL_COLUMNS = [
    "EVENT_TYPE",
    "STATE",
    "MONTH_NAME",
    "MAGNITUDE_TYPE_clean",
]

POLY_NUMERIC_SUBSET = [
    "month_sin",
    "month_cos",
    "hour_sin",
    "hour_cos",
    "BEGIN_LAT",
    "BEGIN_LON",
    "wind_magnitude_knots",
    "hail_magnitude_in",
]

_DAMAGE_PATTERN = re.compile(r"^([0-9]*\.?[0-9]+)\s*([KMBT]?)$")
_MULTIPLIERS = {"": 1.0, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it fully into memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_damage_string(value: object) -> float:
    """Parse NOAA damage string (e.g., '2.50K', '1.00M', '0.00K') into USD float or NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip().upper()
    if s in ("", "NAN", "NONE", "NULL"):
        return np.nan
    match = _DAMAGE_PATTERN.fullmatch(s)
    if not match:
        raise ValueError(f"Unrecognized NOAA damage string: {value!r}")
    amount = float(match.group(1))
    suffix = match.group(2)
    return amount * _MULTIPLIERS[suffix]


def parse_damage_series(series: pd.Series) -> pd.Series:
    """Vectorized-safe parsing of a NOAA damage column preserving missing values as NaN."""
    return series.map(parse_damage_string).astype("float64")


def validate_schema(df: pd.DataFrame) -> None:
    """Verify all 51 expected NOAA Storm Events columns are present."""
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing expected NOAA columns: {missing}")


def load_raw_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load and validate the NOAA Storm Events 2024 CSV dataset."""
    csv_path = path or resolve_dataset_path()
    df = pd.read_csv(csv_path, low_memory=False)
    validate_schema(df)
    return df


def compute_duration_hours(df: pd.DataFrame) -> pd.Series:
    """Compute non-negative event duration in hours from NOAA BEGIN/END timestamps."""
    begin_dt = pd.to_datetime(df["BEGIN_DATE_TIME"], format="%d-%b-%y %H:%M:%S", errors="coerce")
    end_dt = pd.to_datetime(df["END_DATE_TIME"], format="%d-%b-%y %H:%M:%S", errors="coerce")
    dur = (end_dt - begin_dt).dt.total_seconds() / 3600.0
    return dur.clip(lower=0.0)


def prepare_supervised_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Attach DAMAGE_PROPERTY_USD and PROPERTY_DAMAGE_OCCURRED without altering unknown rows."""
    out = df.copy()
    out["DAMAGE_PROPERTY_USD"] = parse_damage_series(out["DAMAGE_PROPERTY"])
    out["DAMAGE_CROPS_USD"] = parse_damage_series(out["DAMAGE_CROPS"])

    target = pd.Series(np.nan, index=out.index, dtype="float64")
    known_mask = out["DAMAGE_PROPERTY_USD"].notna()
    target.loc[known_mask] = (out.loc[known_mask, "DAMAGE_PROPERTY_USD"] > 0.0).astype("float64")
    out["PROPERTY_DAMAGE_OCCURRED"] = target
    return out


class EventFeatureBuilder(BaseEstimator, TransformerMixin):
    """Derive leakage-free, unit-aware meteorological features from the 8 inference inputs."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=RAW_FEATURE_COLUMNS)

        event_type = df["EVENT_TYPE"].fillna("Unknown").astype(str).str.strip()
        state = df["STATE"].fillna("Unknown").astype(str).str.strip().str.upper()
        month_name = df["MONTH_NAME"].fillna("Unknown").astype(str).str.strip()

        month_num = month_name.map(MONTH_TO_NUM).fillna(6.0).astype("float64")
        month_angle = 2.0 * np.pi * (month_num - 1.0) / 12.0
        month_sin = np.sin(month_angle)
        month_cos = np.cos(month_angle)

        begin_time_num = pd.to_numeric(df["BEGIN_TIME"], errors="coerce").fillna(1200.0).clip(0, 2359)
        hours = np.floor(begin_time_num / 100.0).clip(0, 23)
        minutes = (begin_time_num % 100.0).clip(0, 59)
        begin_hour_float = hours + minutes / 60.0
        hour_angle = 2.0 * np.pi * begin_hour_float / 24.0
        hour_sin = np.sin(hour_angle)
        hour_cos = np.cos(hour_angle)

        lat = pd.to_numeric(df["BEGIN_LAT"], errors="coerce").astype("float64")
        lon = pd.to_numeric(df["BEGIN_LON"], errors="coerce").astype("float64")
        has_coordinates = (lat.notna() & lon.notna()).astype("float64")

        mag = pd.to_numeric(df["MAGNITUDE"], errors="coerce").astype("float64")
        has_magnitude = mag.notna().astype("float64")

        is_wind = event_type.isin(WIND_EVENT_TYPES).astype("float64")
        is_hail = event_type.isin(HAIL_EVENT_TYPES).astype("float64")

        wind_mag = np.where((is_wind == 1.0) & mag.notna(), mag, 0.0)
        hail_mag = np.where((is_hail == 1.0) & mag.notna(), mag, 0.0)

        mag_type_clean = (
            df["MAGNITUDE_TYPE"]
            .fillna("NONE")
            .astype(str)
            .str.strip()
            .str.upper()
            .replace({"": "NONE", "NAN": "NONE"})
        )

        return pd.DataFrame(
            {
                "month_num": month_num,
                "month_sin": month_sin,
                "month_cos": month_cos,
                "begin_hour_float": begin_hour_float,
                "hour_sin": hour_sin,
                "hour_cos": hour_cos,
                "has_coordinates": has_coordinates,
                "BEGIN_LAT": lat,
                "BEGIN_LON": lon,
                "has_magnitude": has_magnitude,
                "is_wind_event": is_wind,
                "is_hail_event": is_hail,
                "wind_magnitude_knots": wind_mag,
                "hail_magnitude_in": hail_mag,
                "EVENT_TYPE": event_type,
                "STATE": state,
                "MONTH_NAME": month_name,
                "MAGNITUDE_TYPE_clean": mag_type_clean,
            },
            index=df.index,
        )


def build_preprocessor(mode: Literal["scaled", "unscaled", "nonnegative"] = "scaled") -> Pipeline:
    """Create an end-to-end preprocessing Pipeline matching model mathematical assumptions."""
    if mode == "scaled":
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
    elif mode == "unscaled":
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])
    elif mode == "nonnegative":
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler(feature_range=(0.0, 1.0))),
        ])
    else:
        raise ValueError(f"Unsupported preprocessing mode: {mode}")

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipe, ENGINEERED_NUMERIC_COLUMNS),
            ("cat", cat_pipe, ENGINEERED_CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline([
        ("features", EventFeatureBuilder()),
        ("encode", col_transformer),
    ])


def get_clean_feature_names(preprocessor: Pipeline) -> list[str]:
    """Extract readable feature names from a fitted preprocessing Pipeline."""
    col_transformer: ColumnTransformer = preprocessor.named_steps["encode"]
    names = list(col_transformer.get_feature_names_out())
    cleaned = []
    for name in names:
        name = name.replace("EVENT_TYPE_", "Event: ")
        name = name.replace("STATE_", "State: ")
        name = name.replace("MONTH_NAME_", "Month: ")
        name = name.replace("MAGNITUDE_TYPE_clean_", "MagType: ")
        cleaned.append(name)
    return cleaned


class LogTargetRegressor(BaseEstimator, RegressorMixin):
    """Fits an estimator on log1p(USD) and transforms predictions safely back to USD."""

    def __init__(self, estimator, max_log: float = 21.5):
        self.estimator = estimator
        self.max_log = max_log

    def fit(self, X, y):
        y_log = np.log1p(np.clip(np.asarray(y, dtype=float), 0.0, None))
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y_log)
        return self

    def predict(self, X) -> np.ndarray:
        y_log_pred = self.estimator_.predict(X)
        y_log_clipped = np.clip(y_log_pred, 0.0, self.max_log)
        return np.clip(np.expm1(y_log_clipped), 0.0, None)


class PolyNumericSelector(BaseEstimator, TransformerMixin):
    """Select the explicit 8-feature numeric subset for polynomial expansion."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X[POLY_NUMERIC_SUBSET].to_numpy(dtype=float)
