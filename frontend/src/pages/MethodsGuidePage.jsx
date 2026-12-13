import React, { useState } from 'react';
import { BookOpen, CheckCircle2 } from 'lucide-react';

const CATEGORIES = [
  {
    id: 'preprocessing',
    title: 'Data Preprocessing & Evaluation',
    items: [
      {
        name: 'NOAA Damage Parsing & Target Separation',
        definition: 'Deterministic conversion of NOAA string amounts (e.g., 2.50K, 1.00M, 1.25B) into USD floats while keeping blank entries as NaN.',
        principle: 'Separates explicit zero damage ($0.00K) from missing/unreported damage so missing rows are excluded from supervised training rather than treated as zero.',
        why: 'Prevents label corruption on 15,046 missing-damage rows and enables separate binary classification vs conditional positive-loss regression.',
        advantages: ['Preserves ground-truth semantics', 'Zero fabricated zero labels'],
        limitations: ['Reduces supervised classification pool from 69,802 to 54,756 records'],
        status: 'Implemented (preprocessing.py)',
      },
      {
        name: 'Episode-Grouped Splitting & GroupKFold CV',
        definition: 'Partitioning records by EPISODE_ID so related storm events never span Train, Validation, and Test sets.',
        principle: 'Assigns unique EPISODE_ID clusters (~60% Train, ~20% Val, ~20% Test) and runs 5-fold GroupKFold cross-validation inside Train.',
        why: 'Multiple events in one storm episode share synoptic weather context; random row splits would leak episode patterns across evaluation sets.',
        advantages: ['Zero episode leakage verified across all partitions', 'Realistic generalization estimates'],
        limitations: ['Slight variance in split class ratios compared to ungrouped row stratification'],
        status: 'Implemented (splitting.py · 0 overlap)',
      },
      {
        name: 'Unit-Aware Feature Engineering & Scaling',
        definition: 'Separates wind speed (knots) from hail diameter (inches) and applies StandardScaler, unscaled, or MinMaxScaler [0,1] per model family.',
        principle: 'Uses cyclical sin/cos encodings for month and time of day, binary coordinate/magnitude availability flags, and median imputation fit strictly on Train.',
        why: '2-inch hail is extreme whereas 2-knot wind is calm; unit separation avoids invalid numerical comparisons.',
        advantages: ['Consistent 8-input schema across training and Prediction Studio', 'Valid feature ranges for Multinomial NB and SVMs'],
        limitations: ['Omits post-event survey fields (TOR_LENGTH, narratives, injuries) intentionally to prevent leakage'],
        status: 'Implemented (EventFeatureBuilder)',
      },
    ],
  },
  {
    id: 'classification',
    title: 'Classification',
    items: [
      {
        name: 'Majority Class Baseline & Logistic Regression',
        definition: 'Baseline predicts the dominant zero-damage class; Logistic Regression fits a linear decision boundary with L2 regularization.',
        principle: 'Logistic Regression applies the sigmoid function to a weighted linear combination of standardized features to output class probabilities.',
        why: 'Establishes a floor benchmark (Majority) and an interpretable linear probabilistic baseline (with and without 95% PCA).',
        advantages: ['Fast CPU training (<1s)', 'Outputs calibrated-style probabilities and interpretable weights'],
        limitations: ['Cannot directly capture complex nonlinear feature interactions without feature engineering'],
        status: 'Implemented (All 3 variants trained)',
      },
      {
        name: 'K-Nearest Neighbors (Scaled vs Unscaled)',
        definition: 'Non-parametric instance-based classifier predicting by majority vote of the k=15 closest training events.',
        principle: 'Computes Euclidean distance in preprocessed feature space; tested both with StandardScaler and without numeric scaling.',
        why: 'Demonstrates directly on NOAA data why unscaled coordinates/magnitudes distort distance-based neighborhoods.',
        advantages: ['Zero training assumptions', 'Naturally handles localized spatial-seasonal pockets'],
        limitations: ['Higher inference latency and memory footprint (~38 MB joblib) on 33k training rows'],
        status: 'Implemented (Scaled & Unscaled)',
      },
      {
        name: 'Gaussian & Multinomial Naive Bayes',
        definition: 'Probabilistic classifiers applying Bayes theorem under feature conditional-independence assumptions.',
        principle: 'Gaussian NB models continuous likelihoods as Normal distributions; Multinomial NB receives strictly nonnegative MinMaxScaler [0,1] + binary one-hot features.',
        why: 'Evaluates fast generative baselines while respecting Multinomial NB’s nonnegativity requirement.',
        advantages: ['Extremely fast training (<0.1s)', 'Low memory usage'],
        limitations: ['Strong independence assumption across correlated spatial/event one-hot indicators'],
        status: 'Implemented (Both trained)',
      },
      {
        name: 'Linear, Polynomial, RBF & Sigmoid SVMs',
        definition: 'Maximum-margin hyperplane classifiers using linear or kernel transformations.',
        principle: 'Finds the separating margin maximizing distance to support vectors; outputs decision_function margins (explicitly not treated as probabilities).',
        why: 'Compares linear vs nonlinear decision boundaries on meteorological event features.',
        advantages: ['Strong margin regularization in high-dimensional one-hot space'],
        limitations: ['Polynomial, RBF, and Sigmoid SVMs scale O(n²–n³) so they were trained on a reproducible 8,000-row CPU subset'],
        status: 'Implemented (Linear full + 3 kernels on 8k subset)',
      },
      {
        name: 'MLP Neural Network',
        definition: 'Two-hidden-layer (64, 32) feedforward multilayer perceptron trained with ReLU activations and early stopping.',
        principle: 'Learns hierarchical nonlinear representations via backpropagation with Adam optimization.',
        why: 'Tests whether shallow neural networks outperform tree ensembles on tabular storm features.',
        advantages: ['Learns smooth nonlinear combinations of time, location, and hazard type'],
        limitations: ['Less interpretable than linear or tree models; requires feature scaling'],
        status: 'Implemented (Trained full 33k)',
      },
    ],
  },
  {
    id: 'regression',
    title: 'Regression',
    items: [
      {
        name: 'Mean Baseline & Log-Target Linear Regression',
        definition: 'Conditional positive-loss estimators predicting USD damage strictly on events with reported damage > $0.',
        principle: 'Mean Baseline predicts raw USD average; Linear Regression fits Ridge-stabilized linear weights on log1p(USD) and transforms back via expm1.',
        why: 'NOAA positive damage spans $10 to $1B (8 orders of magnitude), so log-target transformation prevents single extreme events from dominating linear fits.',
        advantages: ['Fast, interpretable order-of-magnitude modeling'],
        limitations: ['Raw USD RMSE remains large due to extreme catastrophic outliers not predictable from event type/location alone'],
        status: 'Implemented (Trained on 8,494 positive events)',
      },
      {
        name: 'Polynomial Regression (Degrees 2, 3, 4)',
        definition: 'Polynomial basis expansion restricted to the 8 continuous cyclical, coordinate, and unit-aware magnitude features.',
        principle: 'Expands continuous descriptors up to degree 2/3/4 with Ridge regularization on log1p(USD).',
        why: 'Tests nonlinear spatial and seasonal curvature without combinatorial explosion across 130+ one-hot columns.',
        advantages: ['Degree 2 achieved the lowest validation MAE in USD among full-sample regressors'],
        limitations: ['Higher degrees (3, 4) increase variance and slightly degrade validation MAE'],
        status: 'Implemented (Degrees 2, 3, 4)',
      },
      {
        name: 'KNN, Decision Tree, SVR (Linear/Poly/RBF), Random Forest & MLP Regressors',
        definition: 'Diverse nonlinear conditional positive-loss regressors trained on log1p(USD).',
        principle: 'Compare neighborhood averaging, tree partitioning, epsilon-insensitive support vector margins, bagging forests, and neural regression.',
        why: 'Benchmarks which family best captures conditional damage severity in both original USD MAE and log-scale R².',
        advantages: ['Random Forest achieved the highest log-scale R² (0.4017) on validation'],
        limitations: ['Kernel SVRs (Poly/RBF) used a 5,000-row CPU subset; true loss depends heavily on unrecorded exposure/building density'],
        status: 'Implemented (All 12 regressors trained)',
      },
    ],
  },
  {
    id: 'trees',
    title: 'Decision Trees & Ensemble Learning',
    items: [
      {
        name: 'Decision Tree Classifier',
        definition: 'Depth-bounded (max_depth=14, min_samples_leaf=15) CART classifier.',
        principle: 'Recursively partitions events by Gini impurity across hazard type, state, coordinates, and wind/hail magnitude.',
        why: 'Provides an interpretable nonlinear rule hierarchy.',
        advantages: ['Naturally models conditional interactions (e.g., Wind magnitude only matters for Wind events)'],
        limitations: ['Single trees have higher variance than ensembles'],
        status: 'Implemented (Val F1 = 0.7700)',
      },
      {
        name: 'Bagging & Random Forest Classifiers',
        definition: 'Bootstrap-aggregated ensembles of decision trees (30 trees for Bagging; 150 feature-subsampled trees for Random Forest).',
        principle: 'Trains parallel trees on bootstrap samples and averages predicted class probabilities to slash variance.',
        why: 'Bagging Classifier achieved the highest validation F1-score (0.7829) and ROC-AUC (0.9384), making it the classification champion.',
        advantages: ['Strong generalization without heavy tuning', 'Robust to noisy meteorological reporting'],
        limitations: ['Larger serialized model size than linear classifiers'],
        status: 'Implemented (Bagging = Classification Champion)',
      },
      {
        name: 'AdaBoost & Gradient Boosting Classifiers',
        definition: 'Sequential boosting ensembles correcting prior tree errors.',
        principle: 'AdaBoost reweights misclassified examples over depth-1 stumps; Stochastic Gradient Boosting fits shallow depth-4 trees to binomial deviance gradients.',
        why: 'Tests sequential bias reduction against parallel bagging.',
        advantages: ['Gradient Boosting achieves strong ROC-AUC (0.9356) and compact artifact size'],
        limitations: ['Sequential training takes longer per fold on CPU than Random Forest'],
        status: 'Implemented (Both trained)',
      },
    ],
  },
  {
    id: 'features',
    title: 'Feature Selection & PCA',
    items: [
      {
        name: 'Correlation, Mutual Information & Permutation Importance',
        definition: 'Filter and model-agnostic importance methods ranking predictors inside development data.',
        principle: 'Measures linear Pearson r, nonlinear Mutual Information entropy reduction, and Validation F1 drop when permuting each raw feature.',
        why: 'Identifies which event attributes (e.g., Event Type, State, Coordinates, Magnitude) drive property-damage prediction.',
        advantages: ['Permutation importance directly measures held-out Validation F1 impact'],
        limitations: ['Correlated one-hot indicators can split importance across individual states/event levels'],
        status: 'Implemented (feature_selection.py)',
      },
      {
        name: 'Forward, Backward & Embedded (L1 / Gini) Selection',
        definition: 'Group-safe wrapper selection (SequentialFeatureSelector with GroupKFold) and embedded sparse/tree selection.',
        principle: 'Forward/Backward greedily add or remove features from the top-25 MI pool under 3-fold GroupKFold; L1 Logistic shrinks weak weights to zero.',
        why: 'Compares wrapper subsets against embedded sparsity on the same development partitions.',
        advantages: ['Verifies compact 12-feature subsets without episode leakage'],
        limitations: ['Sequential wrapper search is restricted to top-25 MI candidates for CPU efficiency'],
        status: 'Implemented (All methods completed)',
      },
      {
        name: 'Principal Component Analysis (PCA)',
        definition: 'Orthogonal linear projection capturing maximum variance directions across the 144 standardized features.',
        principle: 'Projects 144 encoded features onto 34 orthogonal components retaining 95.1% total variance (76.4% dimensionality reduction).',
        why: 'Evaluates speed-accuracy trade-offs (Logistic Regression, KNN, RF, MLP with vs without PCA) and powers 2D cluster visualization.',
        advantages: ['Removes collinearity and reduces dimensionality by >76%'],
        limitations: ['Principal components blend features, reducing direct human interpretability; slightly lowers F1 vs un-compressed features'],
        status: 'Implemented (144 → 34 dims @ 95.1% var)',
      },
    ],
  },
  {
    id: 'clustering',
    title: 'Unsupervised Clustering',
    items: [
      {
        name: 'K-Means & Elbow/Silhouette Analysis',
        definition: 'Centroid partitioning across all 69,802 target-free storm events.',
        principle: 'Minimizes within-cluster squared Euclidean distance in 12D PCA space; k=7 selected via silhouette-guided elbow scan (k=2..10).',
        why: 'Discovers dominant meteorological-geographical-seasonal regimes without seeing damage labels.',
        advantages: ['Scales to all 69,802 records in <1 second'],
        limitations: ['Assumes roughly spherical clusters; discovered clusters are statistical patterns, not verified NWS hazard classes'],
        status: 'Implemented (Full 69,802 rows · k=7)',
      },
      {
        name: 'DBSCAN Density Clustering',
        definition: 'Density-based clustering identifying high-density storm regimes plus sparse outlier events (noise = -1).',
        principle: 'Groups points having at least min_samples=18 neighbors within radius eps=1.4 on a 6,000-row reproducible subset.',
        why: 'Explicitly separates rare/unusual storms as noise (-1) rather than forcing them into centroids.',
        advantages: ['Finds arbitrary cluster shapes and isolates 991 anomalous events'],
        limitations: ['Pairwise neighborhood memory scales O(n²), requiring a 6,000-row subset on 8 GB RAM'],
        status: 'Implemented (6,000-row subset · 14 clusters + 991 noise)',
      },
      {
        name: 'Spectral, Ward & Complete-Linkage Hierarchical Clustering',
        definition: 'Graph Laplacian (Spectral) and agglomerative tree-merging (Ward & Complete) clustering methods.',
        principle: 'Spectral partitions a 15-NN similarity graph; Ward minimizes merge variance increase while Complete linkage bounds maximum cluster diameter.',
        why: 'Compares graph and hierarchical structures alongside a bounded 60-event Ward dendrogram.',
        advantages: ['Dendrogram reveals multi-scale event similarity hierarchy'],
        limitations: ['Bounded to 2,000–2,500 row reproducible subsets to control RAM usage on CPU'],
        status: 'Implemented (All 3 + 60-event dendrogram)',
      },
    ],
  },
];

export default function MethodsGuidePage() {
  const [catId, setCatId] = useState('preprocessing');
  const activeCat = CATEGORIES.find((c) => c.id === catId) || CATEGORIES[0];

  return (
    <div className="space-y-5">
      <div className="vault-card p-5">
        <h2 className="text-lg font-semibold text-white flex items-center gap-2">
          <BookOpen className="w-5 h-5 text-cyan-400" />
          ML Methods Guide (Implemented Algorithms Only)
        </h2>
        <p className="text-xs text-slate-400 mt-1">
          Concise viva-ready explanations strictly covering the preprocessing, supervised, feature-analysis, and clustering methods implemented in STORMVAULT.
        </p>

        <div className="flex flex-wrap gap-2 mt-4">
          {CATEGORIES.map((c) => (
            <button
              key={c.id}
              onClick={() => setCatId(c.id)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                catId === c.id
                  ? 'bg-cyan-500 text-slate-950 font-semibold'
                  : 'bg-slate-900 text-slate-300 border border-slate-800 hover:border-cyan-500/40'
              }`}
            >
              {c.title}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {activeCat.items.map((item) => (
          <article key={item.name} className="vault-card p-5 space-y-3">
            <div className="flex items-start justify-between gap-3">
              <h3 className="text-base font-semibold text-cyan-300">{item.name}</h3>
              <span className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 shrink-0 flex items-center gap-1">
                <CheckCircle2 className="w-3 h-3" />
                {item.status}
              </span>
            </div>

            <div className="text-xs space-y-2 text-slate-300 leading-relaxed">
              <p><strong className="text-white">Definition:</strong> {item.definition}</p>
              <p><strong className="text-white">Working Principle:</strong> {item.principle}</p>
              <p><strong className="text-white">Why Applied Here:</strong> {item.why}</p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2 border-t border-slate-800/80 text-[11px]">
              <div>
                <div className="text-emerald-400 font-semibold mb-1">Advantages</div>
                <ul className="list-disc list-inside text-slate-300 space-y-0.5">
                  {item.advantages.map((a, i) => <li key={i}>{a}</li>)}
                </ul>
              </div>
              <div>
                <div className="text-amber-400 font-semibold mb-1">Limitations</div>
                <ul className="list-disc list-inside text-slate-300 space-y-0.5">
                  {item.limitations.map((l, i) => <li key={i}>{l}</li>)}
                </ul>
              </div>
            </div>
          </article>
        ))}
      </div>
    </div>
  );
}
