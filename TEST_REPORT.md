# STORMVAULT — Test & Verification Report

## 1. Automated Test Suite (`tests/test_stormvault.py`)

Command executed after final edits:
```bat
python -m unittest discover -s tests -v
```

Result: **Ran 10 tests in 9.162s — OK (10/10 Passed)**

| Test | Scope Verified | Status |
|---|---|---|
| `test_01_dataset_loading_and_schema` | Loads `69,802 × 51` NOAA CSV, validates all 51 columns, 50 event types, 9,909 episodes, 0 duplicates | PASS |
| `test_02_damage_parsing_and_missing_preservation` | Verifies `0.00K`, `0.00M`, `2.50K`, `1.00M`, `1.25B` parsing and `NaN` preservation for missing values | PASS |
| `test_03_target_creation_counts` | Confirms 54,756 known, 14,260 positive (`1`), 40,496 explicit zero (`0`), 15,046 missing (`NaN`) | PASS |
| `test_04_unit_aware_feature_builder` | Verifies unit separation (`wind_magnitude_knots` vs `hail_magnitude_in`), coordinates flag, `MAGNITUDE_TYPE_clean` | PASS |
| `test_05_episode_group_leakage_prevention` | Verifies zero `EPISODE_ID` overlap across Train (`33,066`), Validation (`10,696`), and Test (`10,994`) | PASS |
| `test_06_model_persistence_and_reports` | Confirms all 17 `clf_*.joblib` and 12 `reg_*.joblib` artifacts exist and champion selection occurred on Validation | PASS |
| `test_07_live_classification_and_regression_inference` | Runs live inference across all 17 classifiers + 12 regressors; confirms SVMs output `decision_margin` (`probability=None`) | PASS |
| `test_08_sqlite_history_crud` | Inserts, queries, and deletes prediction records in `backend/database/stormvault.db` | PASS |
| `test_09_api_endpoints_and_exports` | Exercises all FastAPI route handlers, `/api/predict` + SQLite logging, and CSV export endpoints | PASS |
| `test_10_fastapi_routes_and_pydantic_validation` | Verifies all 17 API route registrations and Pydantic validation rejections (invalid HHMM / invalid month) | PASS |

---

## 2. Frontend Build Verification

Command executed:
```bat
cd frontend && npm run build
```

Result: **PASS** (`vite build` completed in `5.52s`, transforming 1,999 modules into `dist/assets/index-DbF-thb7.js` and `dist/assets/index-pp-0ERZn.css` with zero build errors).

---

## 3. Live Server & Vite Proxy Verification

Both servers are currently running locally:
- **FastAPI Backend:** `http://127.0.0.1:8000`
- **Vite React Frontend:** `http://127.0.0.1:5173`

Live HTTP probes through the Vite proxy (`http://127.0.0.1:5173/` and `/api/health`, `/api/overview`) returned `200 OK` with:
- `artifacts_ready: true`
- `joblib_artifact_count: 31`
- `total_models_trained: 29` (`17` classifiers, `12` regressors)

---

## 4. Model Training Completion Summary

- **Classification (17/17 Models + 5-fold GroupKFold CV):** Completed. Validation Champion: **Bagging Classifier** (Val F1 = `0.7829`, Val ROC-AUC = `0.9384`, Val Accuracy = `0.8930`, CV Mean F1 = `0.7707`, Test F1 = `0.7983`, Test ROC-AUC = `0.9356`).
- **Regression (12/12 Conditional Positive-Loss Models):** Completed. Validation MAE Champion: **Polynomial Regression (Degree 2)** (Val MAE = `$710,751.28`, Test MAE = `$923,500.13`, Val Log-R² = `0.2798`). Random Forest Regressor achieved the highest Val Log-R² (`0.4017`, Val MAE = `$713,076.43`).
- **Clustering (5/5 Methods + Ward Dendrogram):** Completed. K-Means (`k=7`, full 69,802 rows, Silhouette `0.3133`), DBSCAN (6,000 rows, 14 clusters + 991 noise points, Silhouette `0.2126`), Spectral (2,000 rows, Silhouette `0.2437`), Ward (2,500 rows, Silhouette `0.3051`), Complete-Linkage (2,500 rows, Silhouette `0.2425`).
- **Feature Selection & PCA:** Completed (`144 → 34` components retaining `95.11%` variance, `-76.4%` compression).

---

## 5. Known Limitations & Unverified Items

1. **Automated Chrome DevTools Inspection:** The headless/DevTools browser subagent could not attach to Chrome because Chrome remote debugging (`DevToolsActivePort`) was not active on the host. Live UI rendering in a graphical Chrome window remains for manual visual walkthrough at `http://127.0.0.1:5173/`.
2. **CPU Subset Budgets:** Polynomial/RBF/Sigmoid SVMs (8,000 rows), SVR Poly/RBF (5,000 rows), DBSCAN (6,000 rows), Ward/Complete (2,500 rows), and Spectral (2,000 rows) used fixed reproducible subsets to fit comfortably within Intel Core i3 / 8 GB RAM CPU constraints.
3. **Heavy-Tail Monetary Variance:** Conditional positive property damage spans `$10` to `$1,000,000,000`; raw-USD R² remains near `0` because extreme catastrophic losses depend on unrecorded property exposure/value.
