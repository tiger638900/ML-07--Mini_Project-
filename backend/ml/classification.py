"""Phase 3: Sequential training and group-aware evaluation of 17 classification models."""
from __future__ import annotations

import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

from backend.config import EXPORTS_DIR, MODELS_DIR, RANDOM_SEED, REPORTS_DIR, ensure_directories
from backend.ml.evaluation import compute_classification_metrics, sample_roc_and_pr_curves
from backend.ml.preprocessing import (
    RAW_FEATURE_COLUMNS,
    build_preprocessor,
    load_raw_dataset,
    prepare_supervised_targets,
)
from backend.ml.splitting import create_or_load_splits

SVM_KERNEL_SUBSET_SIZE = 8000


def _model_specs() -> list[dict]:
    """Define the 17 classification models with valid preprocessing and CPU-safe budgets."""
    return [
        {
            "slug": "majority_baseline",
            "name": "Majority Class Baseline",
            "family": "Baseline",
            "prep_mode": "scaled",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: DummyClassifier(strategy="most_frequent"),
            "hyperparams": {"strategy": "most_frequent"},
            "notes": "Predicts the dominant class (zero property damage, 74.3% of train).",
        },
        {
            "slug": "logistic_regression",
            "name": "Logistic Regression",
            "family": "Linear",
            "prep_mode": "scaled",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_SEED),
            "hyperparams": {"C": 1.0, "max_iter": 1000},
            "notes": "L2-regularized linear classifier on standardized numeric + one-hot features.",
        },
        {
            "slug": "logistic_regression_pca",
            "name": "Logistic Regression (PCA)",
            "family": "Linear + PCA",
            "prep_mode": "scaled",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: Pipeline([
                ("pca", PCA(n_components=0.95, random_state=RANDOM_SEED)),
                ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_SEED)),
            ]),
            "hyperparams": {"pca_variance": 0.95, "C": 1.0},
            "notes": "Compresses preprocessed space to 95% explained variance via PCA before Logistic Regression.",
        },
        {
            "slug": "knn_scaled",
            "name": "KNN (Scaled)",
            "family": "Instance-Based",
            "prep_mode": "scaled",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
            "hyperparams": {"n_neighbors": 15, "scaled": True},
            "notes": "Distance-based 15-NN after StandardScaler so coordinates and magnitudes do not dominate.",
        },
        {
            "slug": "knn_unscaled",
            "name": "KNN (Unscaled)",
            "family": "Instance-Based",
            "prep_mode": "unscaled",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
            "hyperparams": {"n_neighbors": 15, "scaled": False},
            "notes": "15-NN without numeric scaling; demonstrates sensitivity of Euclidean distance to feature scales.",
        },
        {
            "slug": "gaussian_nb",
            "name": "Gaussian Naive Bayes",
            "family": "Probabilistic",
            "prep_mode": "scaled",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: GaussianNB(var_smoothing=1e-6),
            "hyperparams": {"var_smoothing": 1e-6},
            "notes": "Assumes conditional independence and Gaussian likelihoods across preprocessed features.",
        },
        {
            "slug": "multinomial_nb",
            "name": "Multinomial Naive Bayes",
            "family": "Probabilistic",
            "prep_mode": "nonnegative",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: MultinomialNB(alpha=1.0),
            "hyperparams": {"alpha": 1.0, "scaling": "MinMaxScaler[0,1]"},
            "notes": "Receives strictly nonnegative [0,1] MinMax-scaled numerics + binary one-hot indicators; models feature likelihoods under multinomial counts.",
        },
        {
            "slug": "linear_svm",
            "name": "Linear SVM",
            "family": "Support Vector",
            "prep_mode": "scaled",
            "score_type": "decision_margin",
            "subset_size": None,
            "factory": lambda: LinearSVC(C=1.0, dual="auto", max_iter=3000, random_state=RANDOM_SEED),
            "hyperparams": {"C": 1.0, "kernel": "linear"},
            "notes": "Maximum-margin linear hyperplane; outputs uncalibrated decision_function margins (not probabilities).",
        },
        {
            "slug": "poly_svm",
            "name": "Polynomial Kernel SVM",
            "family": "Support Vector",
            "prep_mode": "scaled",
            "score_type": "decision_margin",
            "subset_size": SVM_KERNEL_SUBSET_SIZE,
            "factory": lambda: SVC(kernel="poly", degree=2, C=1.0, probability=False, random_state=RANDOM_SEED),
            "hyperparams": {"kernel": "poly", "degree": 2, "C": 1.0, "subset_rows": SVM_KERNEL_SUBSET_SIZE},
            "notes": "Trained on a reproducible 8,000-row stratified train subset for CPU tractability; outputs decision margins.",
        },
        {
            "slug": "rbf_svm",
            "name": "RBF Kernel SVM",
            "family": "Support Vector",
            "prep_mode": "scaled",
            "score_type": "decision_margin",
            "subset_size": SVM_KERNEL_SUBSET_SIZE,
            "factory": lambda: SVC(kernel="rbf", C=1.0, probability=False, random_state=RANDOM_SEED),
            "hyperparams": {"kernel": "rbf", "C": 1.0, "subset_rows": SVM_KERNEL_SUBSET_SIZE},
            "notes": "Trained on a reproducible 8,000-row stratified train subset for CPU tractability; outputs decision margins.",
        },
        {
            "slug": "sigmoid_svm",
            "name": "Sigmoid Kernel SVM",
            "family": "Support Vector",
            "prep_mode": "scaled",
            "score_type": "decision_margin",
            "subset_size": SVM_KERNEL_SUBSET_SIZE,
            "factory": lambda: SVC(kernel="sigmoid", C=1.0, probability=False, random_state=RANDOM_SEED),
            "hyperparams": {"kernel": "sigmoid", "C": 1.0, "subset_rows": SVM_KERNEL_SUBSET_SIZE},
            "notes": "Trained on a reproducible 8,000-row stratified train subset for CPU tractability; outputs decision margins.",
        },
        {
            "slug": "decision_tree",
            "name": "Decision Tree Classifier",
            "family": "Tree-Based",
            "prep_mode": "scaled",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: DecisionTreeClassifier(max_depth=14, min_samples_leaf=15, random_state=RANDOM_SEED),
            "hyperparams": {"max_depth": 14, "min_samples_leaf": 15},
            "notes": "Depth-bounded CART decision tree mitigating overfitting.",
        },
        {
            "slug": "bagging",
            "name": "Bagging Classifier",
            "family": "Ensemble",
            "prep_mode": "scaled",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: BaggingClassifier(
                estimator=DecisionTreeClassifier(max_depth=14, min_samples_leaf=10, random_state=RANDOM_SEED),
                n_estimators=30,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            "hyperparams": {"n_estimators": 30, "base_max_depth": 14},
            "notes": "Bootstrap-aggregated decision trees reducing variance.",
        },
        {
            "slug": "random_forest",
            "name": "Random Forest Classifier",
            "family": "Ensemble",
            "prep_mode": "scaled",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: RandomForestClassifier(
                n_estimators=150,
                max_depth=20,
                min_samples_leaf=4,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            "hyperparams": {"n_estimators": 150, "max_depth": 20, "min_samples_leaf": 4},
            "notes": "150 decorrelated trees with random feature subsampling at each split.",
        },
        {
            "slug": "adaboost",
            "name": "AdaBoost Classifier",
            "family": "Ensemble",
            "prep_mode": "scaled",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: AdaBoostClassifier(
                n_estimators=80,
                learning_rate=0.5,
                algorithm="SAMME",
                random_state=RANDOM_SEED,
            ),
            "hyperparams": {"n_estimators": 80, "learning_rate": 0.5, "algorithm": "SAMME"},
            "notes": "Adaptive boosting over depth-1 decision stumps.",
        },
        {
            "slug": "gradient_boosting",
            "name": "Gradient Boosting Classifier",
            "family": "Ensemble",
            "prep_mode": "scaled",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: GradientBoostingClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                subsample=0.8,
                random_state=RANDOM_SEED,
            ),
            "hyperparams": {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.1, "subsample": 0.8},
            "notes": "Stochastic gradient-boosted shallow regression trees optimizing binomial deviance.",
        },
        {
            "slug": "mlp_classifier",
            "name": "MLP Neural Network",
            "family": "Neural Network",
            "prep_mode": "scaled",
            "score_type": "probability",
            "subset_size": None,
            "factory": lambda: MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=35,
                early_stopping=True,
                n_iter_no_change=5,
                random_state=RANDOM_SEED,
            ),
            "hyperparams": {"hidden_layer_sizes": [64, 32], "max_iter": 35, "early_stopping": True},
            "notes": "Two-hidden-layer feedforward neural network with ReLU activations and early stopping.",
        },
    ]


def _extract_scores(estimator, X_mat: np.ndarray, score_type: str) -> np.ndarray:
    """Return predicted probabilities for positive class or decision margins (never conflated)."""
    if score_type == "probability" and hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X_mat)
        if probs.shape[1] == 2:
            return probs[:, 1]
        return np.zeros(len(X_mat), dtype=float)
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X_mat)
    return estimator.predict(X_mat).astype(float)


def _deterministic_subset(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    size: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Select a reproducible episode-balanced subset for quadratic kernel SVMs."""
    rng = np.random.RandomState(RANDOM_SEED)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = int(round(size * (len(pos_idx) / len(y))))
    n_neg = size - n_pos
    chosen = np.concatenate([
        rng.choice(pos_idx, size=min(n_pos, len(pos_idx)), replace=False),
        rng.choice(neg_idx, size=min(n_neg, len(neg_idx)), replace=False),
    ])
    chosen.sort()
    return X_raw.iloc[chosen].reset_index(drop=True), y[chosen], groups[chosen]


def run_classification_training() -> dict:
    """Train all 17 classifiers sequentially, run 5-fold GroupKFold CV, and persist reports."""
    ensure_directories()
    splits = create_or_load_splits()
    raw_df = load_raw_dataset()
    df = prepare_supervised_targets(raw_df)

    train_df = df.loc[splits["train_idx"]].reset_index(drop=True)
    val_df = df.loc[splits["val_idx"]].reset_index(drop=True)
    test_df = df.loc[splits["test_idx"]].reset_index(drop=True)

    X_train_raw = train_df[RAW_FEATURE_COLUMNS]
    y_train = train_df["PROPERTY_DAMAGE_OCCURRED"].astype(int).to_numpy()
    g_train = train_df["EPISODE_ID"].to_numpy()

    X_val_raw = val_df[RAW_FEATURE_COLUMNS]
    y_val = val_df["PROPERTY_DAMAGE_OCCURRED"].astype(int).to_numpy()

    X_test_raw = test_df[RAW_FEATURE_COLUMNS]
    y_test = test_df["PROPERTY_DAMAGE_OCCURRED"].astype(int).to_numpy()

    # Pre-fit each preprocessing mode strictly on training data (avoid repeated transforms)
    preprocessors = {}
    X_train_mats = {}
    X_val_mats = {}
    X_test_mats = {}
    for mode in ("scaled", "unscaled", "nonnegative"):
        prep = build_preprocessor(mode=mode)
        X_train_mats[mode] = prep.fit_transform(X_train_raw)
        X_val_mats[mode] = prep.transform(X_val_raw)
        X_test_mats[mode] = prep.transform(X_test_raw)
        preprocessors[mode] = prep

    gkf = GroupKFold(n_splits=5)
    models_report = []

    for spec in _model_specs():
        slug = spec["slug"]
        mode = spec["prep_mode"]
        score_type = spec["score_type"]
        subset_size = spec["subset_size"]

        print(f"[Classification] Training {spec['name']}...")
        t0 = time.perf_counter()

        if subset_size is not None:
            X_sub_raw, y_sub, g_sub = _deterministic_subset(X_train_raw, y_train, g_train, subset_size)
            sub_prep = build_preprocessor(mode=mode)
            X_fit_mat = sub_prep.fit_transform(X_sub_raw)
            y_fit = y_sub
            g_fit = g_sub
            fitted_prep = sub_prep
            X_val_mat = fitted_prep.transform(X_val_raw)
            X_test_mat = fitted_prep.transform(X_test_raw)
        else:
            X_fit_mat = X_train_mats[mode]
            y_fit = y_train
            g_fit = g_train
            fitted_prep = preprocessors[mode]
            X_val_mat = X_val_mats[mode]
            X_test_mat = X_test_mats[mode]

        estimator = spec["factory"]()
        estimator.fit(X_fit_mat, y_fit)
        train_time_sec = round(time.perf_counter() - t0, 3)

        # Save full inference pipeline (preprocessing + trained estimator)
        full_pipeline = Pipeline([
            ("preprocessor", fitted_prep),
            ("classifier", estimator),
        ])
        joblib.dump(full_pipeline, MODELS_DIR / f"clf_{slug}.joblib")

        # Validation & Test evaluation
        y_val_pred = estimator.predict(X_val_mat)
        y_val_score = _extract_scores(estimator, X_val_mat, score_type)
        val_metrics = compute_classification_metrics(y_val, y_val_pred, y_val_score)
        val_curves = sample_roc_and_pr_curves(y_val, y_val_score)

        y_test_pred = estimator.predict(X_test_mat)
        y_test_score = _extract_scores(estimator, X_test_mat, score_type)
        test_metrics = compute_classification_metrics(y_test, y_test_pred, y_test_score)

        # 5-fold GroupKFold Cross-Validation inside training set (preventing episode leakage)
        cv_f1, cv_acc, cv_prec, cv_rec, cv_auc = [], [], [], [], []
        cv_source_raw = X_sub_raw if subset_size is not None else X_train_raw
        for fold_tr, fold_va in gkf.split(cv_source_raw, y_fit, g_fit):
            fold_prep = build_preprocessor(mode=mode)
            X_ftr = fold_prep.fit_transform(cv_source_raw.iloc[fold_tr])
            X_fva = fold_prep.transform(cv_source_raw.iloc[fold_va])
            fold_est = spec["factory"]()
            fold_est.fit(X_ftr, y_fit[fold_tr])
            fp = fold_est.predict(X_fva)
            fs = _extract_scores(fold_est, X_fva, score_type)
            fm = compute_classification_metrics(y_fit[fold_va], fp, fs)
            cv_f1.append(fm["f1_score"])
            cv_acc.append(fm["accuracy"])
            cv_prec.append(fm["precision"])
            cv_rec.append(fm["recall"])
            cv_auc.append(fm["roc_auc"] if fm["roc_auc"] is not None else 0.5)

        entry = {
            "slug": slug,
            "name": spec["name"],
            "family": spec["family"],
            "score_type": score_type,
            "is_subset": subset_size is not None,
            "train_sample_count": int(len(y_fit)),
            "train_time_sec": train_time_sec,
            "hyperparams": spec["hyperparams"],
            "notes": spec["notes"],
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "roc_curve": val_curves["roc_curve"],
            "pr_curve": val_curves["pr_curve"],
            "cv": {
                "strategy": "GroupKFold (EPISODE_ID)",
                "n_splits": 5,
                "fold_f1_scores": cv_f1,
                "fold_accuracy_scores": cv_acc,
                "fold_roc_auc_scores": cv_auc,
                "mean_f1": round(float(np.mean(cv_f1)), 4),
                "std_f1": round(float(np.std(cv_f1)), 4),
                "mean_accuracy": round(float(np.mean(cv_acc)), 4),
                "mean_precision": round(float(np.mean(cv_prec)), 4),
                "mean_recall": round(float(np.mean(cv_rec)), 4),
                "mean_roc_auc": round(float(np.mean(cv_auc)), 4),
            },
        }
        models_report.append(entry)
        print(
            f"   -> val F1={val_metrics['f1_score']:.4f}, "
            f"AUC={val_metrics['roc_auc']:.4f}, "
            f"CV F1={entry['cv']['mean_f1']:.4f} ({train_time_sec}s)"
        )

    # Predeclared champion selection: Validation F1-score among full-train models
    # Tie-breaker: Validation ROC-AUC -> Balanced Accuracy -> lower training time
    full_candidates = [m for m in models_report if not m["is_subset"]]
    champion = max(
        full_candidates,
        key=lambda m: (
            m["validation_metrics"]["f1_score"],
            m["validation_metrics"]["roc_auc"] or 0.0,
            m["validation_metrics"]["balanced_accuracy"],
            -m["train_time_sec"],
        ),
    )
    champion_slug = champion["slug"]

    for m in models_report:
        m["is_champion"] = m["slug"] == champion_slug

    report = {
        "selection_protocol": {
            "primary_metric": "validation_f1_score",
            "tie_breakers": ["validation_roc_auc", "validation_balanced_accuracy", "faster_train_time"],
            "selected_on": "validation",
            "full_train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "test_samples": int(len(y_test)),
            "class_balance_train": {
                "positive_damage": int(np.sum(y_train == 1)),
                "zero_damage": int(np.sum(y_train == 0)),
                "positive_rate": round(float(np.mean(y_train)), 4),
            },
            "subset_note": (
                f"Polynomial, RBF, and Sigmoid kernel SVMs were trained on a reproducible {SVM_KERNEL_SUBSET_SIZE}-row "
                "train subset due to O(n^2)-O(n^3) kernel scaling on CPU and are excluded from fair full-sample champion ranking."
            ),
        },
        "champion": {
            "slug": champion["slug"],
            "name": champion["name"],
            "validation_f1": champion["validation_metrics"]["f1_score"],
            "validation_roc_auc": champion["validation_metrics"]["roc_auc"],
            "validation_accuracy": champion["validation_metrics"]["accuracy"],
            "test_f1": champion["test_metrics"]["f1_score"],
            "test_roc_auc": champion["test_metrics"]["roc_auc"],
            "test_accuracy": champion["test_metrics"]["accuracy"],
            "cv_mean_f1": champion["cv"]["mean_f1"],
        },
        "total_models": len(models_report),
        "models": models_report,
    }

    with open(REPORTS_DIR / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Save CSV leaderboard export
    rows_csv = []
    for m in models_report:
        vm = m["validation_metrics"]
        tm = m["test_metrics"]
        rows_csv.append({
            "Model": m["name"],
            "Family": m["family"],
            "Champion": m["is_champion"],
            "TrainSamples": m["train_sample_count"],
            "ScoreType": m["score_type"],
            "Val_Accuracy": vm["accuracy"],
            "Val_Balanced_Acc": vm["balanced_accuracy"],
            "Val_Precision": vm["precision"],
            "Val_Recall": vm["recall"],
            "Val_F1": vm["f1_score"],
            "Val_ROC_AUC": vm["roc_auc"],
            "CV_Mean_F1": m["cv"]["mean_f1"],
            "CV_Std_F1": m["cv"]["std_f1"],
            "Test_F1": tm["f1_score"],
            "Test_ROC_AUC": tm["roc_auc"],
            "TrainTimeSec": m["train_time_sec"],
        })
    pd.DataFrame(rows_csv).to_csv(EXPORTS_DIR / "classification_leaderboard.csv", index=False)
    return report


if __name__ == "__main__":
    rep = run_classification_training()
    print("Champion:", json.dumps(rep["champion"], indent=2))
