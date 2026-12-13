# STORMVAULT — System Architecture

## 1. High-Level Architecture

STORMVAULT is a local, CPU-optimized Machine Learning Research Platform built around the NOAA Storm Events 2024 CSV dataset (`StormEvents_details-ftp_v1.0_d2024_c20261119.csv`). It cleanly separates **offline reproducible ML training** from **online FastAPI inference & interactive analytics**.

```
┌───────────────────────────┐       HTTP/JSON (Vite Proxy /api)       ┌────────────────────────────┐
│   React + Vite Frontend   │ ◄─────────────────────────────────────► │     FastAPI Backend        │
│  Tailwind + Recharts UI   │                                         │   uvicorn 127.0.0.1:8000   │
└───────────────────────────┘                                         └─────────────┬──────────────┘
                                                                                    │
                             ┌──────────────────────────────┬───────────────────────┴──────────────────────┐
                             ▼                              ▼                                              ▼
                   ┌──────────────────┐          ┌────────────────────┐                         ┌────────────────────┐
                   │  reports/*.json  │          │  models/*.joblib   │                         │  stormvault.db     │
                   │  exports/*.csv   │          │  (29 ML pipelines) │                         │  (SQLite History)  │
                   └──────────────────┘          └────────────────────┘                         └────────────────────┘
```

## 2. Offline ML Training Pipeline (`backend/ml/`)

All training executes sequentially via `python -m backend.ml.train_all` (or `train.bat`) and never re-runs on web server startup:

1. **`audit.py`**: Validates all 51 columns across 69,802 records, computes SHA-256 checksum, audits missingness & duplicates (0), and saves `reports/dataset_audit.json` + CSV exports.
2. **`preprocessing.py`**:
   - `parse_damage_string`: Parses NOAA suffixes (`K`, `M`, `B`, `T`) while preserving missing entries as `NaN` (never silently converted to zero).
   - `EventFeatureBuilder`: Converts the 8 supported prediction inputs (`EVENT_TYPE`, `STATE`, `MONTH_NAME`, `BEGIN_TIME`, `MAGNITUDE`, `MAGNITUDE_TYPE`, `BEGIN_LAT`, `BEGIN_LON`) into cyclical time features (`month_sin/cos`, `hour_sin/cos`), coordinate availability indicator (`has_coordinates`), and **unit-aware magnitude features** (`wind_magnitude_knots` vs `hail_magnitude_in`).
   - `build_preprocessor`: Produces `scaled` (`StandardScaler`), `unscaled`, or `nonnegative` (`MinMaxScaler[0,1]`) pipelines tailored to model assumptions.
   - `LogTargetRegressor`: Wraps regression estimators to fit `log1p(USD)` and safely invert predictions back into USD via `expm1`.
3. **`splitting.py`**: Performs stratified episode-grouped splitting by `EPISODE_ID` (~60% Train / ~20% Val / ~20% Test), verifying **0 shared episodes** across partitions and saving `models/dev_reference_events.joblib` (Train + Val only) for similarity lookup.
4. **`classification.py`**: Trains 17 classifiers sequentially + 5-fold `GroupKFold(EPISODE_ID)` cross-validation. Selects the champion strictly on Validation F1-Score, then evaluates on Test.
5. **`regression.py`**: Trains 12 conditional positive-loss regressors on the 14,260 positive-damage events, selects the champion on Validation MAE (USD), and generates scatter/residual/distribution diagnostics.
6. **`clustering.py`**: Runs K-Means (full 69,802 records), DBSCAN (6,000-row subset), Spectral (2,000-row subset), Ward Agglomerative (2,500-row subset), Complete-Linkage Hierarchical (2,500-row subset), plus a 60-row Ward dendrogram on target-free features.
7. **`feature_selection.py`**: Computes Pearson correlation, Mutual Information, group-safe Forward & Backward Sequential Feature Selection, L1 & Random Forest embedded importance, Validation Permutation Importance, and PCA variance/comparison experiments.

## 3. Online Inference Flow (`POST /api/predict`)

1. Pydantic (`PredictionRequest`) validates event type, state, month, 24-hour `HHMM` start time, optional magnitude/coordinates, and probability threshold `[0.05..0.95]`.
2. `_check_input_warnings` flags out-of-distribution magnitudes, unit mismatches (e.g., wind `MAGNITUDE_TYPE` on hail), or omitted coordinates.
3. Saved `clf_*.joblib` pipelines load via `@lru_cache` and evaluate all 17 classifiers. Probabilistic classifiers apply the user-selected threshold to `predict_proba`; SVMs report `decision_margin` separately (`probability = null`).
4. Saved `reg_*.joblib` pipelines generate conditional positive-loss estimates in USD.
5. Nearest historical development events are retrieved strictly from `dev_reference_events.joblib` (Train + Val only).
6. Each inference run is persisted into SQLite (`backend/database/stormvault.db`) via `sqlite_store.py`.

## 4. Model Persistence & Storage

- `models/`: Serialized scikit-learn `Pipeline` `.joblib` artifacts (17 classifiers, 12 regressors, split manifest, dev reference table).
- `reports/`: Structured JSON reports (`dataset_audit.json`, `classification_report.json`, `regression_report.json`, `clustering_report.json`, `feature_analysis_report.json`, `split_manifest.json`, `training_manifest.json`).
- `exports/`: Downloadable CSV leaderboards and audits served via `GET /api/export/{report_name}`.
- `backend/database/stormvault.db`: Local SQLite database storing prediction history with search, filter, delete, and CSV export support.
