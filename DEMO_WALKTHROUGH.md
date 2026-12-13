# STORMVAULT — 7-Minute Examiner Demo Walkthrough

## Minute 0:00 – 1:00 · Problem Statement & Overview
- **Open**: `http://127.0.0.1:5173` (Overview tab).
- **Show**:
  - Header chips (`Classification`, `Regression`, `Clustering`, `Feature Analysis`, `PCA`, `Cross-Validation`).
  - The 6 live KPI cards pulled directly from `reports/*.json` (Validation-selected Champion, Peak F1, ROC-AUC, 29 total trained models, 5-fold `GroupKFold` CV score, and PCA compression `144 → 34` dimensions retaining `95.1%` variance).
  - Toggle the **Model Performance — Classification Metrics** buttons (`F1-Score` → `Accuracy` → `ROC-AUC` → `Recall`). Point out how `Majority Class Baseline` achieves ~74.8% Accuracy by predicting zero damage for everything, yet scores `0.0000` F1—proving why F1-Score and Balanced Accuracy are essential.

## Minute 1:00 – 2:30 · Data Atlas & Leakage Prevention
- **Navigate**: **Data Atlas** tab.
- **Show**:
  - Verified NOAA 2024 figures: 69,802 rows, 51 columns, 50 event types, 9,909 episodes, 0 duplicates.
  - Explain **Property Damage Breakdown**: 14,260 positive, 40,496 explicit `$0`, and 15,046 missing (`NaN`) excluded from supervised training rather than silently zeroed.
  - Point out the **Missing-Value Audit** (why `BEGIN_LAT`/`BEGIN_LON` are missing for 39.6% of records—zone-level events like Drought/Heat—and why missing coordinates are never fabricated) and the **Correlation Heatmap** + **Observed Geo Scatter**.

## Minute 2:30 – 4:00 · Model Arena (Classification, CV, ROC & Regression)
- **Navigate**: **Model Arena** tab.
- **Show**:
  - **Radar** & **CV Scores**: Highlight 5-fold `GroupKFold(EPISODE_ID)` ensuring zero episode leakage.
  - **ROC Curves** & **Confusion Matrices**: Compare Validation vs Held-Out Test matrices (`TN`, `FP`, `FN`, `TP`).
  - **Regression** sub-tab: Explain **Conditional Positive-Loss Estimation** (`> $0` only), why `log1p(USD)` training is necessary for `$10–$1B` heavy tails, and compare Validation MAE (champion Polynomial Degree 2) vs Log-R² (Random Forest `0.4017`).

## Minute 4:00 – 5:15 · Cluster Explorer & Feature Lab
- **Navigate**: **Cluster Explorer** tab.
- **Show**: Switch between K-Means (`k=7` on all 69,802 rows), DBSCAN (highlighting noise/outlier count), Spectral, Ward, and Complete-Linkage Hierarchical clustering + the Ward Dendrogram. Emphasize that damage targets are excluded and clusters are statistical patterns, not official NWS hazard classes.
- **Navigate**: **Feature Lab** tab.
- **Show**: Compare Mutual Information, L1 Embedded, RF Gini, Forward/Backward group-safe selection, Validation Permutation Importance, and **With vs Without PCA** performance comparison.

## Minute 5:15 – 6:30 · Prediction Studio (Live Local Inference)
- **Navigate**: **Prediction Studio** tab.
- **Action**: Click **Severe T-Storm Wind (OK)** preset, adjust the **Probability Decision Threshold** slider, and click **Run Multi-Model Inference**.
- **Show**:
  - Champion prediction & probability, Conditional Positive-Loss estimate in USD, and Cross-Model Agreement (noting agreement ≠ calibrated confidence).
  - Scroll to the **All 17 Trained Classifier Predictions** table—point out how SVMs explicitly show `Decision Margin` instead of fake probabilities.
  - Show **Similar Historical Development Events** retrieved strictly from Train + Val.
  - Try **Drought Zone (AZ)** (blank coordinates/magnitude) to demonstrate honest out-of-range/missing-coordinate warnings.

## Minute 6:30 – 7:00 · Experiment History & ML Methods Guide
- **Navigate**: **Experiment History** tab to show the predictions logged live to SQLite (`stormvault.db`), filter/search, and CSV export.
- **Navigate**: **ML Methods Guide** tab to show concise viva-ready explanations strictly matching implemented algorithms.
