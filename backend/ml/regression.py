"""Phase 4: Conditional positive-loss regression training (12 models) and diagnostics."""
from __future__ import annotations

import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import LinearSVR, SVR
from sklearn.tree import DecisionTreeRegressor

from backend.config import EXPORTS_DIR, MODELS_DIR, RANDOM_SEED, REPORTS_DIR, ensure_directories
from backend.ml.evaluation import compute_regression_metrics
from backend.ml.preprocessing import (
    POLY_NUMERIC_SUBSET,
    RAW_FEATURE_COLUMNS,
    EventFeatureBuilder,
    LogTargetRegressor,
    PolyNumericSelector,
    build_preprocessor,
    load_raw_dataset,
    prepare_supervised_targets,
)
from backend.ml.splitting import create_or_load_splits

SVR_SUBSET_SIZE = 5000


def _build_poly_pipeline(degree: int, alpha: float) -> Pipeline:
    """Build a bounded polynomial regression pipeline on the 8 core continuous features."""
    return Pipeline([
        ("features", EventFeatureBuilder()),
        ("select", PolyNumericSelector()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("reg", LogTargetRegressor(Ridge(alpha=alpha, random_state=RANDOM_SEED))),
    ])


def _reg_specs() -> list[dict]:
    """Define all 12 conditional positive-loss regression models."""
    return [
        {
            "slug": "mean_baseline",
            "name": "Mean Baseline",
            "family": "Baseline",
            "pipeline_mode": "standard",
            "log_target": False,
            "subset_size": None,
            "factory": lambda: DummyRegressor(strategy="mean"),
            "hyperparams": {"strategy": "mean_usd"},
            "notes": "Predicts the training sample mean in USD; sensitive to extreme billion-dollar tail events.",
        },
        {
            "slug": "linear_regression",
            "name": "Linear Regression",
            "family": "Linear",
            "pipeline_mode": "standard",
            "log_target": True,
            "subset_size": None,
            "factory": lambda: LogTargetRegressor(Ridge(alpha=1.0, random_state=RANDOM_SEED)),
            "hyperparams": {"target_transform": "log1p", "l2_alpha": 1.0},
            "notes": "Linear model trained on log1p(USD) with mild L2 stabilization for one-hot collinearity and inverted via expm1.",
        },
        {
            "slug": "poly_deg2",
            "name": "Polynomial Regression (Degree 2)",
            "family": "Polynomial",
            "pipeline_mode": "poly",
            "degree": 2,
            "alpha": 10.0,
            "log_target": True,
            "subset_size": None,
            "hyperparams": {"degree": 2, "features": POLY_NUMERIC_SUBSET, "alpha": 10.0},
            "notes": "Degree-2 expansion restricted to the 8 cyclical time, coordinate, and unit-aware magnitude features.",
        },
        {
            "slug": "poly_deg3",
            "name": "Polynomial Regression (Degree 3)",
            "family": "Polynomial",
            "pipeline_mode": "poly",
            "degree": 3,
            "alpha": 50.0,
            "log_target": True,
            "subset_size": None,
            "hyperparams": {"degree": 3, "features": POLY_NUMERIC_SUBSET, "alpha": 50.0},
            "notes": "Degree-3 expansion on the 8-feature continuous subset with Ridge regularization.",
        },
        {
            "slug": "poly_deg4",
            "name": "Polynomial Regression (Degree 4)",
            "family": "Polynomial",
            "pipeline_mode": "poly",
            "degree": 4,
            "alpha": 200.0,
            "log_target": True,
            "subset_size": None,
            "hyperparams": {"degree": 4, "features": POLY_NUMERIC_SUBSET, "alpha": 200.0},
            "notes": "Degree-4 expansion on the 8-feature continuous subset showing higher-order variance trade-offs.",
        },
        {
            "slug": "knn_regressor",
            "name": "KNN Regressor",
            "family": "Instance-Based",
            "pipeline_mode": "standard",
            "log_target": True,
            "subset_size": None,
            "factory": lambda: LogTargetRegressor(KNeighborsRegressor(n_neighbors=15, n_jobs=-1)),
            "hyperparams": {"n_neighbors": 15, "target_transform": "log1p"},
            "notes": "15-nearest-neighbor regression on standardized features predicting log1p(USD).",
        },
        {
            "slug": "decision_tree_reg",
            "name": "Decision Tree Regressor",
            "family": "Tree-Based",
            "pipeline_mode": "standard",
            "log_target": True,
            "subset_size": None,
            "factory": lambda: LogTargetRegressor(
                DecisionTreeRegressor(max_depth=10, min_samples_leaf=20, random_state=RANDOM_SEED)
            ),
            "hyperparams": {"max_depth": 10, "min_samples_leaf": 20, "target_transform": "log1p"},
            "notes": "Depth-bounded regression tree trained on log1p(USD).",
        },
        {
            "slug": "svr_linear",
            "name": "SVR — Linear",
            "family": "Support Vector",
            "pipeline_mode": "standard",
            "log_target": True,
            "subset_size": None,
            "factory": lambda: LogTargetRegressor(
                LinearSVR(C=0.5, dual="auto", max_iter=3000, random_state=RANDOM_SEED)
            ),
            "hyperparams": {"kernel": "linear", "C": 0.5, "target_transform": "log1p"},
            "notes": "Epsilon-insensitive linear Support Vector Regression on log1p(USD).",
        },
        {
            "slug": "svr_poly",
            "name": "SVR — Polynomial",
            "family": "Support Vector",
            "pipeline_mode": "standard",
            "log_target": True,
            "subset_size": SVR_SUBSET_SIZE,
            "factory": lambda: LogTargetRegressor(SVR(kernel="poly", degree=2, C=1.0)),
            "hyperparams": {"kernel": "poly", "degree": 2, "C": 1.0, "subset_rows": SVR_SUBSET_SIZE},
            "notes": f"Trained on a reproducible {SVR_SUBSET_SIZE}-row positive-damage subset for CPU efficiency.",
        },
        {
            "slug": "svr_rbf",
            "name": "SVR — RBF",
            "family": "Support Vector",
            "pipeline_mode": "standard",
            "log_target": True,
            "subset_size": SVR_SUBSET_SIZE,
            "factory": lambda: LogTargetRegressor(SVR(kernel="rbf", C=1.0)),
            "hyperparams": {"kernel": "rbf", "C": 1.0, "subset_rows": SVR_SUBSET_SIZE},
            "notes": f"Trained on a reproducible {SVR_SUBSET_SIZE}-row positive-damage subset for CPU efficiency.",
        },
        {
            "slug": "random_forest_reg",
            "name": "Random Forest Regressor",
            "family": "Ensemble",
            "pipeline_mode": "standard",
            "log_target": True,
            "subset_size": None,
            "factory": lambda: LogTargetRegressor(
                RandomForestRegressor(
                    n_estimators=120,
                    max_depth=16,
                    min_samples_leaf=5,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                )
            ),
            "hyperparams": {"n_estimators": 120, "max_depth": 16, "min_samples_leaf": 5, "target_transform": "log1p"},
            "notes": "120-tree Random Forest predicting log1p(USD) conditioned on positive damage.",
        },
        {
            "slug": "mlp_reg",
            "name": "MLP Regressor",
            "family": "Neural Network",
            "pipeline_mode": "standard",
            "log_target": True,
            "subset_size": None,
            "factory": lambda: LogTargetRegressor(
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    max_iter=60,
                    early_stopping=True,
                    n_iter_no_change=5,
                    random_state=RANDOM_SEED,
                )
            ),
            "hyperparams": {"hidden_layer_sizes": [64, 32], "max_iter": 60, "target_transform": "log1p"},
            "notes": "Two-hidden-layer neural regressor trained on log1p(USD) with early stopping.",
        },
    ]


def _build_diagnostics(
    val_df: pd.DataFrame,
    y_val_true: np.ndarray,
    y_val_pred: np.ndarray,
    max_points: int = 350,
) -> dict:
    """Create scatter, residual, and distribution diagnostics for interactive frontend charts."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = len(y_val_true)
    idx = rng.choice(n, size=min(max_points, n), replace=False) if n > max_points else np.arange(n)

    scatter = []
    for i in idx:
        actual = float(y_val_true[i])
        pred = float(max(0.0, y_val_pred[i]))
        log_act = float(np.log1p(actual))
        log_pred = float(np.log1p(pred))
        scatter.append({
            "actual_usd": round(actual, 2),
            "predicted_usd": round(pred, 2),
            "residual_usd": round(actual - pred, 2),
            "log_actual": round(log_act, 3),
            "log_predicted": round(log_pred, 3),
            "log_residual": round(log_act - log_pred, 3),
            "event_type": str(val_df.iloc[i]["EVENT_TYPE"]),
            "state": str(val_df.iloc[i]["STATE"]),
        })

    # Log-residual histogram
    log_residuals = np.log1p(y_val_true) - np.log1p(np.clip(y_val_pred, 0.0, None))
    hist_counts, hist_edges = np.histogram(log_residuals, bins=16)
    residual_hist = [
        {
            "bin_label": f"{hist_edges[k]:.1f} to {hist_edges[k+1]:.1f}",
            "bin_center": round(float((hist_edges[k] + hist_edges[k + 1]) / 2.0), 2),
            "count": int(hist_counts[k]),
        }
        for k in range(len(hist_counts))
    ]

    # Actual vs Estimated Damage Distribution buckets
    bins = [0, 1_000, 5_000, 10_000, 25_000, 100_000, 500_000, 1_000_000, 1e12]
    labels = ["<$1K", "$1K-$5K", "$5K-$10K", "$10K-$25K", "$25K-$100K", "$100K-$500K", "$500K-$1M", ">$1M"]
    act_counts = pd.cut(y_val_true, bins=bins, labels=labels, right=False).value_counts().reindex(labels, fill_value=0)
    pred_counts = pd.cut(np.clip(y_val_pred, 0.0, None), bins=bins, labels=labels, right=False).value_counts().reindex(labels, fill_value=0)
    dist_compare = [
        {
            "bucket": lbl,
            "actual_count": int(act_counts[lbl]),
            "predicted_count": int(pred_counts[lbl]),
        }
        for lbl in labels
    ]

    return {
        "scatter_points": scatter,
        "residual_histogram": residual_hist,
        "distribution_comparison": dist_compare,
    }


def run_regression_training() -> dict:
    """Train all 12 conditional positive-loss regression models and persist reports."""
    ensure_directories()
    splits = create_or_load_splits()
    raw_df = load_raw_dataset()
    df = prepare_supervised_targets(raw_df)

    train_df = df.loc[splits["reg_train_idx"]].reset_index(drop=True)
    val_df = df.loc[splits["reg_val_idx"]].reset_index(drop=True)
    test_df = df.loc[splits["reg_test_idx"]].reset_index(drop=True)

    X_train_raw = train_df[RAW_FEATURE_COLUMNS]
    y_train = train_df["DAMAGE_PROPERTY_USD"].to_numpy(dtype=float)

    X_val_raw = val_df[RAW_FEATURE_COLUMNS]
    y_val = val_df["DAMAGE_PROPERTY_USD"].to_numpy(dtype=float)

    X_test_raw = test_df[RAW_FEATURE_COLUMNS]
    y_test = test_df["DAMAGE_PROPERTY_USD"].to_numpy(dtype=float)

    std_prep = build_preprocessor(mode="scaled")
    X_train_mat = std_prep.fit_transform(X_train_raw)
    X_val_mat = std_prep.transform(X_val_raw)
    X_test_mat = std_prep.transform(X_test_raw)

    models_report = []
    val_preds_by_slug = {}

    for spec in _reg_specs():
        slug = spec["slug"]
        subset_size = spec["subset_size"]
        print(f"[Regression] Training {spec['name']}...")
        t0 = time.perf_counter()

        if spec["pipeline_mode"] == "poly":
            full_pipeline = _build_poly_pipeline(degree=spec["degree"], alpha=spec["alpha"])
            full_pipeline.fit(X_train_raw, y_train)
            y_val_pred = full_pipeline.predict(X_val_raw)
            y_test_pred = full_pipeline.predict(X_test_raw)
            train_count = len(y_train)
        else:
            if subset_size is not None:
                rng = np.random.RandomState(RANDOM_SEED)
                sub_idx = np.sort(rng.choice(len(y_train), size=min(subset_size, len(y_train)), replace=False))
                sub_prep = build_preprocessor(mode="scaled")
                X_fit = sub_prep.fit_transform(X_train_raw.iloc[sub_idx])
                y_fit = y_train[sub_idx]
                est = spec["factory"]()
                est.fit(X_fit, y_fit)
                full_pipeline = Pipeline([("preprocessor", sub_prep), ("regressor", est)])
                y_val_pred = est.predict(sub_prep.transform(X_val_raw))
                y_test_pred = est.predict(sub_prep.transform(X_test_raw))
                train_count = len(y_fit)
            else:
                est = spec["factory"]()
                est.fit(X_train_mat, y_train)
                full_pipeline = Pipeline([("preprocessor", std_prep), ("regressor", est)])
                y_val_pred = est.predict(X_val_mat)
                y_test_pred = est.predict(X_test_mat)
                train_count = len(y_train)

        train_time_sec = round(time.perf_counter() - t0, 3)
        joblib.dump(full_pipeline, MODELS_DIR / f"reg_{slug}.joblib")

        val_metrics = compute_regression_metrics(y_val, y_val_pred)
        test_metrics = compute_regression_metrics(y_test, y_test_pred)
        val_preds_by_slug[slug] = y_val_pred

        entry = {
            "slug": slug,
            "name": spec["name"],
            "family": spec["family"],
            "is_subset": subset_size is not None,
            "train_sample_count": int(train_count),
            "train_time_sec": train_time_sec,
            "hyperparams": spec["hyperparams"],
            "notes": spec["notes"],
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
        models_report.append(entry)
        print(
            f"   -> val MAE=${val_metrics['mae']:,.2f}, "
            f"RMSE=${val_metrics['rmse']:,.2f}, "
            f"log-R2={val_metrics['log_r2']:.4f} ({train_time_sec}s)"
        )

    # Predeclared champion selection: lowest Validation MAE in USD among full-train models
    full_candidates = [m for m in models_report if not m["is_subset"]]
    champion = min(
        full_candidates,
        key=lambda m: (
            m["validation_metrics"]["mae"],
            m["validation_metrics"]["rmse"],
            m["train_time_sec"],
        ),
    )
    champion_slug = champion["slug"]

    for m in models_report:
        m["is_champion"] = m["slug"] == champion_slug
        m["diagnostics"] = _build_diagnostics(val_df, y_val, val_preds_by_slug[m["slug"]], max_points=250)

    report = {
        "selection_protocol": {
            "primary_metric": "validation_mae_usd",
            "selected_on": "validation",
            "conditioning_note": (
                "Conditional positive-loss estimation: trained and evaluated exclusively on historical events "
                "with reported positive property damage (> $0)."
            ),
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "test_samples": int(len(y_test)),
            "subset_note": (
                f"SVR Polynomial and SVR RBF were trained on a {SVR_SUBSET_SIZE}-row positive-damage subset "
                "for CPU tractability and excluded from full-sample champion ranking."
            ),
            "tail_caveat": (
                "Monetary property damage spans $10 to $1,000,000,000 (right-skewed heavy tail). "
                "Models trained on log1p(USD) minimize relative magnitude error; raw-USD RMSE and R2 remain sensitive to rare catastrophic outliers."
            ),
        },
        "champion": {
            "slug": champion["slug"],
            "name": champion["name"],
            "validation_mae_usd": champion["validation_metrics"]["mae"],
            "validation_rmse_usd": champion["validation_metrics"]["rmse"],
            "validation_r2": champion["validation_metrics"]["r2"],
            "validation_log_r2": champion["validation_metrics"]["log_r2"],
            "test_mae_usd": champion["test_metrics"]["mae"],
            "test_rmse_usd": champion["test_metrics"]["rmse"],
            "test_r2": champion["test_metrics"]["r2"],
        },
        "total_models": len(models_report),
        "models": models_report,
    }

    with open(REPORTS_DIR / "regression_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    rows_csv = []
    for m in models_report:
        vm = m["validation_metrics"]
        tm = m["test_metrics"]
        rows_csv.append({
            "Model": m["name"],
            "Family": m["family"],
            "Champion": m["is_champion"],
            "TrainSamples": m["train_sample_count"],
            "Val_MAE_USD": vm["mae"],
            "Val_RMSE_USD": vm["rmse"],
            "Val_R2": vm["r2"],
            "Val_Log_MAE": vm["log_mae"],
            "Val_Log_R2": vm["log_r2"],
            "Test_MAE_USD": tm["mae"],
            "Test_RMSE_USD": tm["rmse"],
            "Test_R2": tm["r2"],
            "TrainTimeSec": m["train_time_sec"],
        })
    pd.DataFrame(rows_csv).to_csv(EXPORTS_DIR / "regression_leaderboard.csv", index=False)
    return report


if __name__ == "__main__":
    rep = run_regression_training()
    print("Regression Champion:", json.dumps(rep["champion"], indent=2))
