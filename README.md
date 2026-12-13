# STORMVAULT — Extreme Weather & Disaster Impact Intelligence Lab

**STORMVAULT** is a local, CPU-optimized Machine Learning Research Dashboard and Inference Studio built around the **NOAA Storm Events 2024** dataset (`StormEvents_details-ftp_v1.0_d2024_c20261119.csv`).

> **Scientific Scope Notice:** STORMVAULT performs retrospective event-characteristic analysis on historical 2024 NOAA records. It is not an advance storm forecasting service or an official weather alert system.

---

## Verified Dataset Summary
- **Source File:** `data/StormEvents_details-ftp_v1.0_d2024_c20261119.csv`
- **Records / Columns:** 69,802 rows × 51 columns (0 complete duplicate rows)
- **Unique Event Types / Episodes:** 50 hazard types across 9,909 weather episodes
- **Property Damage Labels:**
  - Known entries: **54,756** (14,260 positive > $0; 40,496 explicit $0)
  - Missing/Unknown entries: **15,046** (preserved as missing and excluded from supervised training)

---

## Four Core ML Components

1. **Classification — `PROPERTY_DAMAGE_OCCURRED` (17 Models)**  
   Predicts whether an event reported positive property damage vs explicit zero damage using 5-fold `GroupKFold(EPISODE_ID)` cross-validation and Validation F1 champion selection.
   - **Validation Champion:** `Bagging Classifier` (Val F1 = **0.7829**, Val ROC-AUC = **0.9384**, Val Accuracy = **0.8930**, Test F1 = **0.7983**, Test ROC-AUC = **0.9356**).
   - Kernel SVMs (Polynomial, RBF, Sigmoid) are trained on a reproducible 8,000-row subset and clearly labeled.

2. **Regression — Conditional Positive-Loss Estimation (12 Models)**  
   Trained strictly on the 14,260 positive-damage events (`log1p(USD)` target inverted via `expm1`) and evaluated in original USD (MAE, RMSE, R²) plus log-scale diagnostics.
   - **Validation MAE Champion:** `Polynomial Regression (Degree 2)` (Val MAE = **$710,751.28**, Test MAE = **$923,500.13**; `Random Forest Regressor` achieved highest Val Log-R² = **0.4017**).

3. **Unsupervised Clustering (5 Methods + Dendrogram)**  
   Target-free grouping across timing, coordinates, duration, unit-aware magnitude, and event type:
   - K-Means (`k=7` on all 69,802 records, Silhouette = `0.3133`)
   - DBSCAN (6,000-row subset, 14 clusters + 991 noise points)
   - Spectral Clustering (2,000-row subset)
   - Ward & Complete-Linkage Hierarchical Clustering (2,500-row subset + 60-event Ward dendrogram)

4. **Feature Analysis & PCA**  
   Pearson correlation, Mutual Information, group-safe Forward/Backward Sequential Selection, L1 & Random Forest embedded importance, Validation Permutation Importance, and PCA compression (`144 → 34` dimensions retaining **95.1%** variance).

---

## Tech Stack
- **Backend:** Python 3.11+, FastAPI, Uvicorn, scikit-learn, pandas, NumPy, SciPy, joblib, Pydantic, SQLite
- **Frontend:** React, Vite, Tailwind CSS, Recharts, Lucide React

---

## Setup & Startup (Windows)

### 1. Install Dependencies
```bat
pip install -r requirements.txt
cd frontend
npm install
cd ..
```

### 2. Run Reproducible Offline ML Training (Optional — Pre-trained Artifacts Included)
```bat
train.bat
```
This runs `python -m backend.ml.train_all` sequentially, regenerating `models/*.joblib`, `reports/*.json`, and `exports/*.csv`.

### 3. Start the Application
```bat
start.bat
```
- **Frontend Dashboard:** `http://127.0.0.1:5173`
- **FastAPI Docs:** `http://127.0.0.1:8000/docs`

### 4. Run Automated Tests
```bat
python -m unittest discover -s tests -v
```

---

## API Endpoints
- `GET /api/health` — Artifact readiness & model inventory
- `GET /api/overview` — 6 KPIs, classifier metrics, regression/clustering summaries
- `GET /api/dataset/stats` · `/api/dataset/preview` · `/api/dataset/audit`
- `GET /api/models/classification` · `/api/models/regression` · `/api/models/roc` · `/api/models/confusion` · `/api/models/cross-validation`
- `GET /api/clustering/results` · `GET /api/features/importance` · `GET /api/features/pca`
- `POST /api/predict` — Live multi-model inference + SQLite logging
- `GET /api/history` · `DELETE /api/history`
- `GET /api/export/{report_name}` · `GET /api/export/history.csv`

---

## Honest Limitations
- **Heavy-Tail Regression Error:** Reported positive losses range from $10 to $1B. Without parcel-level property exposure or building density data, raw-USD R² remains near zero even though log-scale R² reaches `0.4017`.
- **Retrospective Scope:** Features reflect event metadata recorded in NOAA reports rather than real-time forecast telemetry.
- **CPU Subset Bounds:** Polynomial/RBF/Sigmoid SVMs (8k rows), SVR Poly/RBF (5k rows), DBSCAN (6k), Ward/Complete (2.5k), and Spectral (2k) use reproducible subsets to keep RAM usage well below 8 GB.
