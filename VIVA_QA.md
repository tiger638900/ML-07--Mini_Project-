# STORMVAULT — Viva Questions & Answers

## 1. Classification & Regression
**Q1. Why did you separate Classification (`PROPERTY_DAMAGE_OCCURRED`) and Regression (`DAMAGE_PROPERTY_USD > 0`) instead of training a single regressor on all records?**  
Zero-inflated heavy-tailed target distributions (~74% exact zeros and positive losses spanning $10 to $1B) cause single-stage regressors to predict biased middle values that neither identify zero-damage events nor estimate positive magnitudes accurately. Separating binary occurrence classification from conditional positive-loss regression aligns each stage with its true statistical distribution.

**Q2. Why did you choose F1-Score over Accuracy to pick the Classification Champion?**  
In the 54,756 known-damage records, 73.96% are explicit $0 and 26.04% are positive property damage. A trivial Majority Class Baseline scores ~74.8% Accuracy on Validation while catching 0% of damaging storms (F1 = 0.0000). F1-Score balances Precision and Recall on the minority positive-damage class.

**Q3. Why is the Regression output labeled "Conditional Positive-Loss Estimation"?**  
Because the 12 regression models are trained exclusively on the 14,260 historical events where reported property damage exceeded $0. Therefore, a regression prediction estimates monetary damage *conditioned on* positive damage occurring, not unconditional expected loss across all storms.

**Q4. Why did you train regression models on `log1p(USD)` and invert via `expm1`?**  
Positive property damage spans 8 orders of magnitude ($10 to $1,000,000,000). Minimizing squared error in raw USD lets a handful of $100M–$1B catastrophic events dominate gradients and R². Modeling `log1p(USD)` stabilizes variance across orders of magnitude, while evaluation in both original USD (MAE, RMSE, R²) and log-scale (Log-R²) gives honest visibility into tail sensitivity.

**Q5. Why must SVM `decision_function` scores not be treated as probabilities?**  
Standard SVMs (`LinearSVC`, `SVC(probability=False)`) output signed geometric distances from the separating hyperplane, not calibrated posterior probabilities in `[0, 1]`. STORMVAULT explicitly separates `score_type="probability"` from `score_type="decision_margin"` in both API payloads and UI tables.

## 2. Data Leakage & Preprocessing
**Q6. What is Episode Leakage and how did STORMVAULT prevent it?**  
NOAA assigns an `EPISODE_ID` to multi-event storm systems (e.g., one tornado outbreak or winter storm across multiple counties). If events from the same episode appear in both Train and Validation/Test, models memorize episode-level weather context. We partitioned all data by `EPISODE_ID` (~60% Train / ~20% Val / ~20% Test) and used 5-fold `GroupKFold(EPISODE_ID)` for CV and wrapper selection, verifying **0 shared episodes** across partitions.

**Q7. Why were 15,046 rows with missing `DAMAGE_PROPERTY` excluded instead of replaced with `$0`?**  
NOAA explicitly uses `0.00K` when zero damage was verified and leaves `DAMAGE_PROPERTY` blank when damage was unknown or unreported. Coercing missing values to zero would inject false negatives and corrupt supervised labels.

**Q8. Which columns were excluded to prevent target/post-outcome leakage?**  
`DAMAGE_PROPERTY` (target), `DAMAGE_CROPS`, `INJURIES_DIRECT/INDIRECT`, `DEATHS_DIRECT/INDIRECT`, `EVENT_ID`, `EVENT_NARRATIVE` / `EPISODE_NARRATIVE`, and post-survey fields (`TOR_LENGTH`, `TOR_WIDTH`, `TOR_F_SCALE`). Only the 8 retrospective event-characteristic inputs supported by Prediction Studio were used.

**Q9. How does preprocessing handle `MAGNITUDE` units and `MultinomialNB`?**  
Wind events report `MAGNITUDE` in knots (`EG`/`MG`/`MS`/`ES`), whereas hail events report diameter in inches. `EventFeatureBuilder` separates `wind_magnitude_knots` and `hail_magnitude_in` so 2-inch hail is never compared numerically to 2-knot wind. For `MultinomialNB`, continuous features are scaled into `[0, 1]` via `MinMaxScaler` alongside binary one-hot indicators to satisfy nonnegativity.

## 3. PCA & Feature Selection
**Q10. How did PCA perform compared to original features?**  
PCA compressed 144 standardized features to 34 orthogonal components while retaining 95.1% of total variance (-76.4% dimensionality). However, because principal components blend sparse one-hot hazard indicators, classifiers like Logistic Regression and Random Forest achieved higher Validation F1 on the original interpretable features than on PCA-compressed features.

**Q11. How do Filter, Wrapper, Embedded, and Permutation Importance differ?**  
- **Filter** (Pearson correlation, Mutual Information): Scores each feature independently before modeling.
- **Wrapper** (Forward/Backward `SequentialFeatureSelector`): Evaluates subsets using 3-fold `GroupKFold` CV F1.
- **Embedded** (L1 Logistic Regression, Random Forest Gini): Performs selection inside model training.
- **Permutation Importance**: Measures Validation F1 drop when shuffling each raw input feature, capturing true generalization contribution.

## 4. Unsupervised Clustering
**Q12. Why were property-damage columns excluded from Clustering?**  
Clustering is unsupervised pattern discovery across timing, geography, duration, magnitude, and hazard type. Including damage outcomes would turn clustering into target-leaked grouping rather than natural weather-regime discovery.

**Q13. Why did DBSCAN, Spectral, and Hierarchical clustering use bounded subsets while K-Means ran on all 69,802 rows?**  
K-Means scales linearly $O(n \cdot k \cdot d)$ and finished all 69,802 records in <1 second. In contrast, DBSCAN neighborhood graphs, Spectral affinity matrices, and Agglomerative distance matrices scale quadratically $O(n^2)$ in memory, so bounded reproducible subsets (6,000, 2,000, and 2,500 rows) keep peak memory well within an 8 GB RAM CPU budget.
