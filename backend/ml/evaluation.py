"""Evaluation metrics, ROC/PR curve sampling, and regression diagnostics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict:
    """Compute standard binary classification metrics and confusion matrix."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score_safe(y_true, y_pred)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": None,
        "pr_auc": None,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }
    if y_score is not None and len(np.unique(y_score)) > 1:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 4)
        metrics["pr_auc"] = round(float(average_precision_score(y_true, y_score)), 4)
    elif y_score is not None:
        # Constant baseline score (e.g. Majority Class Baseline) -> 0.5 ROC-AUC
        metrics["roc_auc"] = 0.5
        metrics["pr_auc"] = round(float(np.mean(y_true)), 4)
    return metrics


def recall_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    positives = int(np.sum(y_true == 1))
    if positives == 0:
        return 0.0
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return tp / positives


def sample_roc_and_pr_curves(
    y_true: np.ndarray,
    y_score: np.ndarray,
    max_points: int = 60,
) -> dict:
    """Compute downsampled ROC and Precision-Recall curves for frontend visualization."""
    if len(np.unique(y_score)) <= 1:
        return {
            "roc_curve": [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 1.0}],
            "pr_curve": [{"recall": 0.0, "precision": float(np.mean(y_true))}, {"recall": 1.0, "precision": float(np.mean(y_true))}],
        }

    fpr, tpr, _ = roc_curve(y_true, y_score)
    if len(fpr) > max_points:
        idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
        fpr, tpr = fpr[idx], tpr[idx]

    prec, rec, _ = precision_recall_curve(y_true, y_score)
    if len(rec) > max_points:
        idx = np.linspace(0, len(rec) - 1, max_points, dtype=int)
        prec, rec = prec[idx], rec[idx]

    return {
        "roc_curve": [
            {"fpr": round(float(x), 4), "tpr": round(float(y), 4)}
            for x, y in zip(fpr, tpr)
        ],
        "pr_curve": [
            {"recall": round(float(r), 4), "precision": round(float(p), 4)}
            for r, p in zip(rec, prec)
        ],
    }


def compute_regression_metrics(
    y_true_usd: np.ndarray,
    y_pred_usd: np.ndarray,
) -> dict:
    """Compute regression metrics in original USD units plus log1p diagnostic metrics."""
    y_pred_clipped = np.clip(y_pred_usd, 0.0, None)
    mae = float(mean_absolute_error(y_true_usd, y_pred_clipped))
    mse = float(mean_squared_error(y_true_usd, y_pred_clipped))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_usd, y_pred_clipped))

    y_true_log = np.log1p(y_true_usd)
    y_pred_log = np.log1p(y_pred_clipped)
    log_mae = float(mean_absolute_error(y_true_log, y_pred_log))
    log_rmse = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    log_r2 = float(r2_score(y_true_log, y_pred_log))

    return {
        "mae": round(mae, 2),
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "log_mae": round(log_mae, 4),
        "log_rmse": round(log_rmse, 4),
        "log_r2": round(log_r2, 4),
    }
