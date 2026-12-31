from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class Database:
    """Thread-safe SQLite repository with WAL mode for MLOpsHub durable state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    task TEXT NOT NULL,
                    target_name TEXT,
                    row_count INTEGER NOT NULL,
                    column_count INTEGER NOT NULL,
                    feature_names_json TEXT NOT NULL,
                    stats_json TEXT NOT NULL,
                    sample_rows_json TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    checksum_sha256 TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(name, version)
                );

                CREATE TABLE IF NOT EXISTS models (
                    id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    dataset_id TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    dataset_version INTEGER NOT NULL,
                    task TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    hyperparameters_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    feature_names_json TEXT NOT NULL,
                    feature_importances_json TEXT NOT NULL,
                    baseline_stats_json TEXT NOT NULL,
                    artifact_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(model_name, version),
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    model_id TEXT,
                    model_name TEXT NOT NULL,
                    model_version INTEGER NOT NULL,
                    dataset_id TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    dataset_version INTEGER NOT NULL,
                    task TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    parameters_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(model_id) REFERENCES models(id),
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
                );

                CREATE TABLE IF NOT EXISTS deployments (
                    id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(model_id) REFERENCES models(id)
                );

                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    deployment_id TEXT,
                    model_id TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    prediction_value TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    drift_score REAL NOT NULL,
                    feature_drift_json TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(deployment_id) REFERENCES deployments(id),
                    FOREIGN KEY(model_id) REFERENCES models(id)
                );

                CREATE TABLE IF NOT EXISTS activity_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    resource_id TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_prediction_logs_created_at
                    ON prediction_logs(created_at);
                CREATE INDEX IF NOT EXISTS idx_prediction_logs_model_id
                    ON prediction_logs(model_id);
                CREATE INDEX IF NOT EXISTS idx_deployments_status
                    ON deployments(status);
                CREATE INDEX IF NOT EXISTS idx_activity_logs_created_at
                    ON activity_logs(created_at);
                """
            )

    def count_rows(self, table: str) -> int:
        allowed = {"datasets", "models", "experiments", "deployments", "prediction_logs", "activity_logs"}
        if table not in allowed:
            raise ValueError(f"Unsupported table: {table}")
        with self.connect() as conn:
            row = conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()
            return int(row["c"]) if row else 0

    def log_activity(
        self, action: str, resource_type: str, resource_id: str, details: dict[str, Any] | None = None
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO activity_logs (action, resource_type, resource_id, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (action, resource_type, resource_id, json.dumps(details or {}), utc_now_iso()),
            )

    def list_activity_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM activity_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "action": r["action"],
                    "resource_type": r["resource_type"],
                    "resource_id": r["resource_id"],
                    "details": json.loads(r["details_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def delete_dataset(self, dataset_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            existing = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            if not existing:
                raise LookupError(f"Dataset '{dataset_id}' not found.")
            ref_count = conn.execute(
                "SELECT COUNT(*) AS c FROM models WHERE dataset_id = ?", (dataset_id,)
            ).fetchone()
            if ref_count and int(ref_count["c"]) > 0:
                raise RuntimeError(
                    "Cannot delete dataset because one or more trained models reference it."
                )
            conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
            return {"id": dataset_id, "file_path": existing["file_path"], "name": existing["name"]}

    def delete_model(self, model_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            existing = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
            if not existing:
                raise LookupError(f"Model '{model_id}' not found.")
            active_dep = conn.execute(
                "SELECT COUNT(*) AS c FROM deployments WHERE model_id = ? AND status = 'active'",
                (model_id,),
            ).fetchone()
            if active_dep and int(active_dep["c"]) > 0:
                raise RuntimeError(
                    "Cannot delete model while it is used by an active deployment."
                )
            conn.execute("DELETE FROM prediction_logs WHERE model_id = ?", (model_id,))
            conn.execute("DELETE FROM deployments WHERE model_id = ?", (model_id,))
            conn.execute("DELETE FROM experiments WHERE model_id = ?", (model_id,))
            conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
            return {"id": model_id, "artifact_path": existing["artifact_path"], "model_name": existing["model_name"]}

    def reset_all_data(self) -> dict[str, list[str]]:
        """Delete all persisted ML records and return file paths to remove from disk."""
        with self.connect() as conn:
            dataset_paths = [
                str(r["file_path"])
                for r in conn.execute("SELECT file_path FROM datasets").fetchall()
            ]
            artifact_paths = [
                str(r["artifact_path"])
                for r in conn.execute("SELECT artifact_path FROM models").fetchall()
            ]
            conn.execute("DELETE FROM prediction_logs")
            conn.execute("DELETE FROM deployments")
            conn.execute("DELETE FROM experiments")
            conn.execute("DELETE FROM models")
            conn.execute("DELETE FROM datasets")
            conn.execute("DELETE FROM activity_logs")
        return {"dataset_paths": dataset_paths, "artifact_paths": artifact_paths}

    def next_dataset_version(self, name: str) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM datasets WHERE name = ?",
                (name,),
            ).fetchone()
            return int(row["max_v"]) + 1 if row else 1

    def next_model_version(self, model_name: str) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM models WHERE model_name = ?",
                (model_name,),
            ).fetchone()
            return int(row["max_v"]) + 1 if row else 1

    def insert_dataset(self, record: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    id, name, version, task, target_name, row_count, column_count,
                    feature_names_json, stats_json, sample_rows_json, file_path,
                    checksum_sha256, source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["name"],
                    record["version"],
                    record["task"],
                    record["target_name"],
                    record["row_count"],
                    record["column_count"],
                    json.dumps(record["feature_names"]),
                    json.dumps(record["stats"]),
                    json.dumps(record["sample_rows"]),
                    record["file_path"],
                    record["checksum_sha256"],
                    record["source"],
                    record["created_at"],
                ),
            )

    def _row_to_dataset(self, row: sqlite3.Row, include_stats: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": row["id"],
            "name": row["name"],
            "version": int(row["version"]),
            "task": row["task"],
            "target_name": row["target_name"],
            "row_count": int(row["row_count"]),
            "column_count": int(row["column_count"]),
            "feature_names": json.loads(row["feature_names_json"]),
            "file_path": row["file_path"],
            "checksum_sha256": row["checksum_sha256"],
            "source": row["source"],
            "created_at": row["created_at"],
        }
        if include_stats:
            data["stats"] = json.loads(row["stats_json"])
            data["sample_rows"] = json.loads(row["sample_rows_json"])
        return data

    def list_datasets(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM datasets ORDER BY created_at DESC, version DESC"
            ).fetchall()
            return [self._row_to_dataset(r, include_stats=True) for r in rows]

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            return self._row_to_dataset(row, include_stats=True) if row else None

    def insert_model_and_experiment(self, model: dict[str, Any], experiment: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO models (
                    id, model_name, version, dataset_id, dataset_name, dataset_version,
                    task, algorithm, hyperparameters_json, metrics_json, feature_names_json,
                    feature_importances_json, baseline_stats_json, artifact_path, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model["id"],
                    model["model_name"],
                    model["version"],
                    model["dataset_id"],
                    model["dataset_name"],
                    model["dataset_version"],
                    model["task"],
                    model["algorithm"],
                    json.dumps(model["hyperparameters"]),
                    json.dumps(model["metrics"]),
                    json.dumps(model["feature_names"]),
                    json.dumps(model["feature_importances"]),
                    json.dumps(model["baseline_stats"]),
                    model["artifact_path"],
                    model["status"],
                    model["created_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO experiments (
                    id, model_id, model_name, model_version, dataset_id, dataset_name,
                    dataset_version, task, algorithm, parameters_json, metrics_json,
                    duration_ms, status, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment["id"],
                    experiment["model_id"],
                    experiment["model_name"],
                    experiment["model_version"],
                    experiment["dataset_id"],
                    experiment["dataset_name"],
                    experiment["dataset_version"],
                    experiment["task"],
                    experiment["algorithm"],
                    json.dumps(experiment["parameters"]),
                    json.dumps(experiment["metrics"]),
                    experiment["duration_ms"],
                    experiment["status"],
                    experiment.get("error_message"),
                    experiment["created_at"],
                ),
            )

    def _row_to_model(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "model_name": row["model_name"],
            "version": int(row["version"]),
            "dataset_id": row["dataset_id"],
            "dataset_name": row["dataset_name"],
            "dataset_version": int(row["dataset_version"]),
            "task": row["task"],
            "algorithm": row["algorithm"],
            "hyperparameters": json.loads(row["hyperparameters_json"]),
            "metrics": json.loads(row["metrics_json"]),
            "feature_names": json.loads(row["feature_names_json"]),
            "feature_importances": json.loads(row["feature_importances_json"]),
            "baseline_stats": json.loads(row["baseline_stats_json"]),
            "artifact_path": row["artifact_path"],
            "status": row["status"],
            "created_at": row["created_at"],
        }

    def list_models(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM models ORDER BY created_at DESC, version DESC"
            ).fetchall()
            return [self._row_to_model(r) for r in rows]

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
            return self._row_to_model(row) if row else None

    def update_model_status(self, model_id: str, status: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            cursor = conn.execute("UPDATE models SET status = ? WHERE id = ?", (status, model_id))
            if cursor.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
            return self._row_to_model(row) if row else None

    def list_experiments(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC, model_version DESC"
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "model_id": r["model_id"],
                    "model_name": r["model_name"],
                    "model_version": int(r["model_version"]),
                    "dataset_id": r["dataset_id"],
                    "dataset_name": r["dataset_name"],
                    "dataset_version": int(r["dataset_version"]),
                    "task": r["task"],
                    "algorithm": r["algorithm"],
                    "parameters": json.loads(r["parameters_json"]),
                    "metrics": json.loads(r["metrics_json"]),
                    "duration_ms": float(r["duration_ms"]),
                    "status": r["status"],
                    "error_message": r["error_message"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def upsert_deployment(
        self, deployment_id: str, model_id: str, model_name: str, model_version: int, endpoint: str
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            # Keep a single active deployment per endpoint slot for clean default routing.
            if endpoint == "/predict":
                conn.execute(
                    "UPDATE deployments SET status = 'inactive', updated_at = ? WHERE endpoint = '/predict' AND status = 'active'",
                    (now,),
                )
            conn.execute(
                """
                INSERT INTO deployments (id, model_id, model_name, model_version, status, endpoint, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'active', ?, ?, ?)
                """,
                (deployment_id, model_id, model_name, model_version, endpoint, now, now),
            )
            conn.execute("UPDATE models SET status = 'production' WHERE id = ?", (model_id,))
        dep = self.get_deployment(deployment_id)
        assert dep is not None
        return dep

    def _row_to_deployment(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "model_id": row["model_id"],
            "model_name": row["model_name"],
            "model_version": int(row["model_version"]),
            "task": row["task"] if "task" in row.keys() else None,
            "algorithm": row["algorithm"] if "algorithm" in row.keys() else None,
            "feature_names": json.loads(row["feature_names_json"])
            if "feature_names_json" in row.keys() and row["feature_names_json"]
            else [],
            "status": row["status"],
            "endpoint": row["endpoint"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_deployments(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT d.*, m.task, m.algorithm, m.feature_names_json
                FROM deployments d
                LEFT JOIN models m ON d.model_id = m.id
                ORDER BY d.updated_at DESC
                """
            ).fetchall()
            return [self._row_to_deployment(r) for r in rows]

    def get_deployment(self, deployment_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT d.*, m.task, m.algorithm, m.feature_names_json
                FROM deployments d
                LEFT JOIN models m ON d.model_id = m.id
                WHERE d.id = ?
                """,
                (deployment_id,),
            ).fetchone()
            return self._row_to_deployment(row) if row else None

    def get_active_deployment_for_model(self, model_id: str | None = None) -> dict[str, Any] | None:
        with self.connect() as conn:
            if model_id:
                row = conn.execute(
                    """
                    SELECT d.*, m.task, m.algorithm, m.feature_names_json
                    FROM deployments d
                    LEFT JOIN models m ON d.model_id = m.id
                    WHERE d.model_id = ? AND d.status = 'active'
                    ORDER BY d.updated_at DESC
                    LIMIT 1
                    """,
                    (model_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT d.*, m.task, m.algorithm, m.feature_names_json
                    FROM deployments d
                    LEFT JOIN models m ON d.model_id = m.id
                    WHERE d.status = 'active'
                    ORDER BY d.updated_at DESC
                    LIMIT 1
                    """
                ).fetchone()
            return self._row_to_deployment(row) if row else None

    def update_deployment_status(self, deployment_id: str, status: str) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT endpoint FROM deployments WHERE id = ?", (deployment_id,)
            ).fetchone()
            if not existing:
                return None
            if status == "active" and existing["endpoint"] == "/predict":
                conn.execute(
                    "UPDATE deployments SET status = 'inactive', updated_at = ? WHERE endpoint = '/predict' AND status = 'active' AND id != ?",
                    (now, deployment_id),
                )
            conn.execute(
                "UPDATE deployments SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, deployment_id),
            )
        return self.get_deployment(deployment_id)

    def insert_prediction_log(self, log: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO prediction_logs (
                    deployment_id, model_id, input_json, prediction_value, latency_ms,
                    drift_score, feature_drift_json, status_code, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log.get("deployment_id"),
                    log["model_id"],
                    json.dumps(log["input"]),
                    str(log["prediction_value"]),
                    float(log["latency_ms"]),
                    float(log["drift_score"]),
                    json.dumps(log.get("feature_drift", [])),
                    int(log["status_code"]),
                    log.get("error_message"),
                    log["created_at"],
                ),
            )

    def list_prediction_logs(self, limit: int = 500) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM prediction_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "deployment_id": r["deployment_id"],
                    "model_id": r["model_id"],
                    "input": json.loads(r["input_json"]),
                    "prediction_value": r["prediction_value"],
                    "latency_ms": float(r["latency_ms"]),
                    "drift_score": float(r["drift_score"]),
                    "feature_drift": json.loads(r["feature_drift_json"]),
                    "status_code": int(r["status_code"]),
                    "error_message": r["error_message"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
