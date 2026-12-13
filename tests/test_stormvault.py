"""Comprehensive automated test suite for STORMVAULT."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from backend.api.routes import (
    PredictionRequest,
    export_history_csv,
    export_report,
    get_classification_models,
    get_clustering_results,
    get_confusion_matrices,
    get_cross_validation,
    get_dataset_audit,
    get_dataset_preview,
    get_dataset_stats,
    get_feature_importance,
    get_history,
    get_overview,
    get_pca_results,
    get_regression_models,
    get_roc_curves,
    health,
    post_predict,
    remove_history,
)
from backend.config import EXPECTED_COLUMNS, MODELS_DIR, REPORTS_DIR, resolve_dataset_path
from backend.database.sqlite_store import (
    delete_prediction_history,
    init_db,
    list_prediction_history,
    save_prediction_record,
)
from backend.ml.preprocessing import (
    RAW_FEATURE_COLUMNS,
    EventFeatureBuilder,
    load_raw_dataset,
    parse_damage_string,
    prepare_supervised_targets,
    validate_schema,
)
from backend.ml.splitting import create_or_load_splits
from backend.services.inference import predict_storm_event


class TestStormVaultPipeline(unittest.TestCase):
    def test_01_dataset_loading_and_schema(self):
        path = resolve_dataset_path()
        self.assertTrue(path.exists())
        df = load_raw_dataset(path)
        self.assertEqual(df.shape, (69802, 51))
        self.assertEqual(list(df.columns), EXPECTED_COLUMNS)
        validate_schema(df)
        self.assertEqual(int(df.duplicated().sum()), 0)
        self.assertEqual(int(df["EVENT_TYPE"].nunique()), 50)
        self.assertEqual(int(df["EPISODE_ID"].nunique()), 9909)

    def test_02_damage_parsing_and_missing_preservation(self):
        self.assertEqual(parse_damage_string("0.00K"), 0.0)
        self.assertEqual(parse_damage_string("0.00M"), 0.0)
        self.assertEqual(parse_damage_string("2.50K"), 2500.0)
        self.assertEqual(parse_damage_string("1.00M"), 1_000_000.0)
        self.assertEqual(parse_damage_string("1.25B"), 1_250_000_000.0)
        self.assertTrue(np.isnan(parse_damage_string(None)))
        self.assertTrue(np.isnan(parse_damage_string(np.nan)))
        self.assertTrue(np.isnan(parse_damage_string("")))

    def test_03_target_creation_counts(self):
        df = prepare_supervised_targets(load_raw_dataset())
        known = int(df["DAMAGE_PROPERTY_USD"].notna().sum())
        pos = int((df["PROPERTY_DAMAGE_OCCURRED"] == 1.0).sum())
        zero = int((df["PROPERTY_DAMAGE_OCCURRED"] == 0.0).sum())
        unknown = int(df["PROPERTY_DAMAGE_OCCURRED"].isna().sum())
        self.assertEqual(known, 54756)
        self.assertEqual(pos, 14260)
        self.assertEqual(zero, 40496)
        self.assertEqual(unknown, 15046)

    def test_04_unit_aware_feature_builder(self):
        sample = pd.DataFrame(
            [
                {
                    "EVENT_TYPE": "Thunderstorm Wind",
                    "STATE": "OKLAHOMA",
                    "MONTH_NAME": "May",
                    "BEGIN_TIME": 1830,
                    "MAGNITUDE": 65.0,
                    "MAGNITUDE_TYPE": "EG",
                    "BEGIN_LAT": 35.47,
                    "BEGIN_LON": -97.52,
                },
                {
                    "EVENT_TYPE": "Hail",
                    "STATE": "TEXAS",
                    "MONTH_NAME": "April",
                    "BEGIN_TIME": 1700,
                    "MAGNITUDE": 2.0,
                    "MAGNITUDE_TYPE": None,
                    "BEGIN_LAT": np.nan,
                    "BEGIN_LON": np.nan,
                },
            ],
            columns=RAW_FEATURE_COLUMNS,
        )
        feats = EventFeatureBuilder().transform(sample)
        self.assertEqual(feats.loc[0, "wind_magnitude_knots"], 65.0)
        self.assertEqual(feats.loc[0, "hail_magnitude_in"], 0.0)
        self.assertEqual(feats.loc[0, "has_coordinates"], 1.0)
        self.assertEqual(feats.loc[1, "wind_magnitude_knots"], 0.0)
        self.assertEqual(feats.loc[1, "hail_magnitude_in"], 2.0)
        self.assertEqual(feats.loc[1, "has_coordinates"], 0.0)
        self.assertEqual(feats.loc[1, "MAGNITUDE_TYPE_clean"], "NONE")

    def test_05_episode_group_leakage_prevention(self):
        splits = create_or_load_splits(force_recompute=False)
        train_eps = set(splits["train_episodes"])
        val_eps = set(splits["val_episodes"])
        test_eps = set(splits["test_episodes"])

        self.assertEqual(len(train_eps & val_eps), 0)
        self.assertEqual(len(train_eps & test_eps), 0)
        self.assertEqual(len(val_eps & test_eps), 0)

        # Verify actual dataframe index partitions share zero EPISODE_IDs
        df = load_raw_dataset()
        tr_e = set(df.loc[splits["train_idx"], "EPISODE_ID"].tolist())
        va_e = set(df.loc[splits["val_idx"], "EPISODE_ID"].tolist())
        te_e = set(df.loc[splits["test_idx"], "EPISODE_ID"].tolist())
        self.assertEqual(len(tr_e & va_e), 0)
        self.assertEqual(len(tr_e & te_e), 0)
        self.assertEqual(len(va_e & te_e), 0)

    def test_06_model_persistence_and_reports(self):
        clf_report = json.loads((REPORTS_DIR / "classification_report.json").read_text(encoding="utf-8"))
        reg_report = json.loads((REPORTS_DIR / "regression_report.json").read_text(encoding="utf-8"))
        self.assertEqual(clf_report["total_models"], 17)
        self.assertEqual(reg_report["total_models"], 12)
        self.assertEqual(clf_report["selection_protocol"]["selected_on"], "validation")
        self.assertEqual(reg_report["selection_protocol"]["selected_on"], "validation")

        for m in clf_report["models"]:
            p = MODELS_DIR / f"clf_{m['slug']}.joblib"
            self.assertTrue(p.exists(), f"Missing {p}")
        for r in reg_report["models"]:
            p = MODELS_DIR / f"reg_{r['slug']}.joblib"
            self.assertTrue(p.exists(), f"Missing {p}")

        # Verify a joblib pipeline loads cleanly
        champ_pipe = joblib.load(MODELS_DIR / f"clf_{clf_report['champion']['slug']}.joblib")
        self.assertTrue(hasattr(champ_pipe, "predict"))

    def test_07_live_classification_and_regression_inference(self):
        payload = {
            "event_type": "Thunderstorm Wind",
            "state": "OKLAHOMA",
            "month_name": "May",
            "begin_time": 1830,
            "magnitude": 70.0,
            "magnitude_type": "EG",
            "begin_lat": 35.47,
            "begin_lon": -97.52,
            "threshold": 0.5,
        }
        res = predict_storm_event(payload, save_history=False)
        self.assertEqual(len(res["all_classifiers"]), 17)
        self.assertEqual(len(res["conditional_regression"]["all_regressors"]), 12)
        self.assertIn(res["champion_classification"]["predicted_class"], (0, 1))
        self.assertGreaterEqual(res["conditional_regression"]["estimated_damage_usd"], 0.0)
        self.assertGreater(len(res["similar_development_events"]), 0)

        # Ensure SVMs return decision_margin with probability=None
        svm_entries = [m for m in res["all_classifiers"] if "SVM" in m["name"]]
        self.assertEqual(len(svm_entries), 4)
        for svm in svm_entries:
            self.assertEqual(svm["score_type"], "decision_margin")
            self.assertIsNone(svm["probability"])
            self.assertIsNotNone(svm["decision_score"])

    def test_08_sqlite_history_crud(self):
        init_db()
        row_id = save_prediction_record(
            {
                "event_type": "Hail",
                "state": "TEXAS",
                "month_name": "April",
                "begin_time": 1600,
                "magnitude": 1.75,
                "magnitude_type": "NONE",
                "begin_lat": 32.7,
                "begin_lon": -96.8,
                "inputs": {"event_type": "Hail"},
                "model_name": "Bagging Classifier",
                "model_version": "1.0.0",
                "predicted_class": 0,
                "predicted_label": "Zero Property Damage",
                "prediction_score": 0.22,
                "score_type": "probability",
                "threshold": 0.5,
                "regression_estimate_usd": 4500.0,
                "regression_model_name": "Polynomial Regression (Degree 2)",
                "agreement_ratio": 0.88,
                "warnings": ["Test record"],
            }
        )
        self.assertGreater(row_id, 0)
        rows = list_prediction_history(search="TEXAS")
        self.assertTrue(any(r["id"] == row_id for r in rows))
        deleted = delete_prediction_history(record_id=row_id)
        self.assertEqual(deleted, 1)

    def test_09_api_endpoints_and_exports(self):
        h = health()
        self.assertEqual(h["status"], "ok")
        self.assertTrue(h["artifacts_ready"])

        ov = get_overview()
        self.assertEqual(ov["kpis"]["total_models_trained"], 29)
        self.assertEqual(len(ov["classification_models"]), 17)

        st = get_dataset_stats()
        self.assertEqual(st["summary"]["total_records"], 69802)

        pr = get_dataset_preview(limit=10)
        self.assertEqual(len(pr["rows"]), 10)

        au = get_dataset_audit()
        self.assertEqual(len(au["column_audit"]), 51)

        self.assertEqual(get_classification_models()["total_models"], 17)
        self.assertEqual(get_regression_models()["total_models"], 12)
        self.assertEqual(len(get_roc_curves()["models"]), 17)
        self.assertEqual(len(get_confusion_matrices()["models"]), 17)
        self.assertEqual(len(get_cross_validation()["models"]), 17)
        self.assertEqual(len(get_clustering_results()["methods"]), 5)
        self.assertEqual(len(get_feature_importance()["permutation_importance"]), 8)
        self.assertIn("variance_curve", get_pca_results())

        req = PredictionRequest(
            event_type="Tornado",
            state="KANSAS",
            month_name="May",
            begin_time=1930,
            threshold=0.5,
            save_history=True,
        )
        pred = post_predict(req)
        hid = pred.get("history_id")
        self.assertIsNotNone(hid)
        hist = get_history(search="KANSAS", event_type=None, state=None, predicted_class=None, limit=200)
        self.assertTrue(any(item["id"] == hid for item in hist["items"]))
        remove_history(id=hid)

        exp = export_report("classification_leaderboard")
        self.assertTrue(Path(exp.path).exists())
        stream_res = export_history_csv()
        self.assertEqual(stream_res.media_type, "text/csv")

    def test_10_fastapi_routes_and_pydantic_validation(self):
        from pydantic import ValidationError
        from backend.main import app

        route_paths = {getattr(r, "path", None) for r in app.routes}
        expected_paths = {
            "/api/health",
            "/api/overview",
            "/api/dataset/stats",
            "/api/dataset/preview",
            "/api/dataset/audit",
            "/api/models/classification",
            "/api/models/regression",
            "/api/models/roc",
            "/api/models/confusion",
            "/api/models/cross-validation",
            "/api/clustering/results",
            "/api/features/importance",
            "/api/features/pca",
            "/api/predict",
            "/api/history",
            "/api/export/history.csv",
            "/api/export/{report_name}",
        }
        self.assertTrue(expected_paths.issubset(route_paths), f"Missing routes: {expected_paths - route_paths}")

        # Valid request
        valid_req = PredictionRequest(
            event_type="Hail",
            state="TEXAS",
            month_name="april",
            begin_time=1715,
            magnitude=2.25,
            magnitude_type="NONE",
            begin_lat=32.78,
            begin_lon=-96.80,
            threshold=0.5,
            save_history=False,
        )
        self.assertEqual(valid_req.month_name, "April")

        # Invalid HHMM minutes (1299)
        with self.assertRaises(ValidationError):
            PredictionRequest(
                event_type="Hail",
                state="TEXAS",
                month_name="April",
                begin_time=1299,
            )

        # Invalid month name
        with self.assertRaises(ValidationError):
            PredictionRequest(
                event_type="Hail",
                state="TEXAS",
                month_name="Smarch",
                begin_time=1200,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
