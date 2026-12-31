from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_client(tmp_path: Path, api_key: str = "") -> TestClient:
    settings = Settings()
    settings.data_dir = tmp_path
    settings.db_path = tmp_path / "test.db"
    settings.datasets_dir = tmp_path / "datasets"
    settings.artifacts_dir = tmp_path / "artifacts"
    settings.api_key = api_key or None
    settings.auto_seed = True
    app = create_app(settings)
    return TestClient(app)


def test_startup_seeding_and_health(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["datasets"] == 3
        assert body["models"] == 1
        assert body["active_deployments"] == 1
        assert body["request_count"] >= 6

        datasets = client.get("/datasets").json()
        names = {d["name"] for d in datasets}
        assert {"iris-species", "diabetes-progression", "sensor-anomalies"}.issubset(names)

        # Idempotency check
        client.app.state.engine.seed_defaults_if_empty()
        assert len(client.get("/datasets").json()) == 3


def test_dataset_upload_versioning_and_validation(tmp_path: Path) -> None:
    csv_v1 = (
        "f1,f2,label\n"
        + "\n".join(f"{i * 0.5},{i * 1.1},{'a' if i < 6 else 'b'}" for i in range(12))
    )
    csv_v2 = (
        "f1,f2,label\n"
        + "\n".join(f"{i * 0.4},{i * 1.3},{'a' if i < 7 else 'b'}" for i in range(14))
    )

    with _make_client(tmp_path) as client:
        # Invalid extension
        bad_ext = client.post(
            "/datasets",
            files={"file": ("data.txt", io.BytesIO(b"a,b\n1,2\n"), "text/plain")},
            data={"name": "bad", "task": "classification", "target_column": "b"},
        )
        assert bad_ext.status_code == 422

        # Missing target column
        bad_target = client.post(
            "/datasets",
            files={"file": ("custom.csv", io.BytesIO(csv_v1.encode()), "text/csv")},
            data={"name": "custom", "task": "classification", "target_column": "missing"},
        )
        assert bad_target.status_code == 422

        # Valid v1 upload
        r1 = client.post(
            "/datasets",
            files={"file": ("custom.csv", io.BytesIO(csv_v1.encode()), "text/csv")},
            data={"name": "custom-clf", "task": "classification", "target_column": "label"},
        )
        assert r1.status_code == 201
        d1 = r1.json()
        assert d1["version"] == 1
        assert d1["row_count"] == 12
        assert d1["stats"]["numeric_columns"] == 2
        assert len(d1["sample_rows"]) == 12

        # Valid v2 upload increments version
        r2 = client.post(
            "/datasets",
            files={"file": ("custom.csv", io.BytesIO(csv_v2.encode()), "text/csv")},
            data={"name": "custom-clf", "task": "classification", "target_column": "label"},
        )
        assert r2.status_code == 201
        assert r2.json()["version"] == 2


def test_full_lifecycle_all_three_tasks(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        datasets = {d["name"]: d for d in client.get("/datasets").json()}

        # 1. Classification
        clf = client.post(
            "/train",
            json={
                "dataset_id": datasets["iris-species"]["id"],
                "model_name": "iris-logreg",
                "task": "classification",
                "algorithm": "logistic_regression",
                "hyperparameters": {"C": 1.5},
                "test_size": 0.25,
            },
        )
        assert clf.status_code == 201
        clf_model = clf.json()
        assert clf_model["version"] == 1
        assert "accuracy" in clf_model["metrics"]
        assert len(clf_model["feature_importances"]) > 0

        # Promote & deploy
        patched = client.patch(f"/models/{clf_model['id']}/status", json={"status": "production"})
        assert patched.status_code == 200
        assert patched.json()["status"] == "production"

        dep = client.post("/deployments", json={"model_id": clf_model["id"], "endpoint": "/predict"})
        assert dep.status_code == 201
        dep_body = dep.json()
        assert dep_body["status"] == "active"

        # Predict using list format
        pred_list = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
        assert pred_list.status_code == 200
        assert pred_list.json()["prediction"] in {"setosa", "versicolor", "virginica"}
        assert pred_list.json()["probabilities"] is not None

        # Predict using dict format and far-out values to trigger higher drift
        pred_drift = client.post(
            f"/predict/{clf_model['id']}",
            json={
                "features": {
                    "sepal_length": 15.0,
                    "sepal_width": 9.0,
                    "petal_length": 12.0,
                    "petal_width": 6.0,
                }
            },
        )
        assert pred_drift.status_code == 200
        assert pred_drift.json()["drift_score"] > 0.5

        # Invalid feature count records error and returns 422
        bad_pred = client.post("/predict", json={"features": [5.1, 3.5]})
        assert bad_pred.status_code == 422

        # 2. Regression
        reg = client.post(
            "/train",
            json={
                "dataset_id": datasets["diabetes-progression"]["id"],
                "model_name": "diabetes-ridge",
                "task": "regression",
                "algorithm": "ridge",
                "hyperparameters": {"alpha": 2.0},
            },
        )
        assert reg.status_code == 201
        assert "r2" in reg.json()["metrics"]
        assert "rmse" in reg.json()["metrics"]

        # 3. Anomaly detection
        anom = client.post(
            "/train",
            json={
                "dataset_id": datasets["sensor-anomalies"]["id"],
                "model_name": "sensor-iforest",
                "task": "anomaly_detection",
                "algorithm": "isolation_forest",
                "hyperparameters": {"contamination": 0.08},
            },
        )
        assert anom.status_code == 201
        anom_model = anom.json()
        assert "outlier_rate" in anom_model["metrics"]

        anom_pred = client.post(
            f"/predict/{anom_model['id']}",
            json={"features": [79.0, 5.5, 114.0, 22.0]},
        )
        assert anom_pred.status_code == 200
        assert anom_pred.json()["prediction"] in {"normal", "anomaly"}

        # Check experiments & monitoring aggregation
        exps = client.get("/experiments").json()
        assert len(exps) == 4  # 1 seeded + 3 trained

        summary = client.get("/monitoring/summary").json()
        assert summary["request_count"] >= 9
        assert summary["error_count"] >= 1
        assert len(summary["feature_drifts"]) > 0
        assert len(summary["recent_logs"]) > 0

        # Simulate traffic helper
        sim = client.post(
            "/monitoring/simulate",
            json={"model_id": clf_model["id"], "count": 5, "drift_multiplier": 1.2},
        )
        assert sim.status_code == 200
        assert len(sim.json()) == 5


def test_api_key_protection_and_404_errors(tmp_path: Path) -> None:
    with _make_client(tmp_path, api_key="secret-test-key") as client:
        # /health stays open
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["api_key_required"] is True

        # Protected endpoint rejects missing key
        unauth = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
        assert unauth.status_code == 401

        # Protected endpoint succeeds with valid key
        auth = client.post(
            "/predict",
            headers={"X-API-Key": "secret-test-key"},
            json={"features": [5.1, 3.5, 1.4, 0.2]},
        )
        assert auth.status_code == 200

        # Missing resources return 404
        assert client.get("/datasets/does-not-exist").status_code == 404
        assert client.get("/models/does-not-exist").status_code == 404


def test_automl_ab_rollback_analysis_and_system_info(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        datasets = {d["name"]: d for d in client.get("/datasets").json()}
        iris_id = datasets["iris-species"]["id"]

        # Dataset quality analysis
        analysis = client.get(f"/datasets/{iris_id}/analysis")
        assert analysis.status_code == 200
        assert analysis.json()["quality_score"] >= 80
        assert len(analysis.json()["recommendations"]) >= 1

        # Cannot delete dataset referenced by trained models
        del_blocked = client.delete(f"/datasets/{iris_id}")
        assert del_blocked.status_code == 409

        # Run AutoML on Iris classification (trains all 5 classification algorithms)
        automl = client.post(
            "/automl",
            json={
                "dataset_id": iris_id,
                "model_prefix": "iris-auto",
                "task": "classification",
                "test_size": 0.25,
            },
        )
        assert automl.status_code == 201
        auto_body = automl.json()
        assert len(auto_body["leaderboard"]) == 5
        best_id = auto_body["best_model_id"]
        second_id = auto_body["leaderboard"][1]["model_id"]

        # A/B prediction comparison
        ab = client.post(
            "/predict/ab",
            json={
                "model_a_id": best_id,
                "model_b_id": second_id,
                "features": [5.1, 3.5, 1.4, 0.2],
            },
        )
        assert ab.status_code == 200
        assert "agreement" in ab.json()

        # Deploy best model and rollback to previous deployment
        old_dep = client.get("/deployments").json()[0]
        new_dep = client.post("/deployments", json={"model_id": best_id, "endpoint": "/predict"})
        assert new_dep.status_code == 201

        rb = client.post(f"/deployments/{old_dep['id']}/rollback")
        assert rb.status_code == 200
        assert rb.json()["status"] == "active"

        # Active model cannot be deleted
        assert client.delete(f"/models/{old_dep['model_id']}").status_code == 409

        # Retrain on drift (forced)
        retrained = client.post("/monitoring/retrain-on-drift", json={"force": True})
        assert retrained.status_code == 201

        # Insights, activity, and system info endpoints
        assert client.get("/insights").status_code == 200
        assert len(client.get("/activity").json()) >= 3
        sys_info = client.get("/system/info").json()
        assert sys_info["cpu_count"] >= 1
        assert "sklearn_version" in sys_info

        # Monitoring includes P50/P95/P99
        mon = client.get("/monitoring/summary").json()
        assert "p50_latency_ms" in mon
        assert "p99_latency_ms" in mon

        # Workspace clear removes all previous data
        cleared = client.post("/system/reset?reseed=false")
        assert cleared.status_code == 200
        assert cleared.json()["datasets"] == 0
        assert cleared.json()["models"] == 0

        # Workspace reset with reseed restores built-in datasets and baseline model
        reseeded = client.post("/system/reset?reseed=true")
        assert reseeded.status_code == 200
        assert reseeded.json()["datasets"] == 3
        assert reseeded.json()["models"] == 1

