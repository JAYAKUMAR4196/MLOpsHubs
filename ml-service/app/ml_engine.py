from __future__ import annotations

import hashlib
import io
import math
import os
import platform
import re
import time
import uuid
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_diabetes, load_iris
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, OneClassSVM
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .config import Settings
from .db import Database, utc_now_iso

ALLOWED_ALGORITHMS: dict[str, dict[str, str]] = {
    "classification": {
        "random_forest": "RandomForestClassifier",
        "logistic_regression": "LogisticRegression",
        "decision_tree": "DecisionTreeClassifier",
        "svm": "SVC",
        "gradient_boosting": "GradientBoostingClassifier",
    },
    "regression": {
        "random_forest": "RandomForestRegressor",
        "linear_regression": "LinearRegression",
        "decision_tree": "DecisionTreeRegressor",
        "ridge": "Ridge",
        "gradient_boosting": "GradientBoostingRegressor",
    },
    "anomaly_detection": {
        "isolation_forest": "IsolationForest",
        "local_outlier_factor": "LocalOutlierFactor",
        "one_class_svm": "OneClassSVM",
    },
}

DEFAULT_ALGORITHM: dict[str, str] = {
    "classification": "random_forest",
    "regression": "random_forest",
    "anomaly_detection": "isolation_forest",
}


class ValidationError(ValueError):
    """Domain validation error mapped to HTTP 422."""


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip().lower()).strip("-")
    return cleaned or "item"


def _round_num(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    f = float(value)
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits)


def classify_drift(score: float, warn: float = 0.25, high: float = 0.60) -> str:
    if score >= high:
        return "high"
    if score >= warn:
        return "moderate"
    return "low"


def compute_dataset_stats(
    df: pd.DataFrame, target_name: str | None, task: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    columns: list[dict[str, Any]] = []
    numeric_cols = 0
    categorical_cols = 0
    total_missing = 0

    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        total_missing += missing
        missing_pct = round((missing / max(len(df), 1)) * 100.0, 2)
        unique_count = int(series.nunique(dropna=True))

        if pd.api.types.is_numeric_dtype(series):
            numeric_cols += 1
            non_null = series.dropna()
            columns.append(
                {
                    "name": str(col),
                    "dtype": "numeric",
                    "missing_count": missing,
                    "missing_pct": missing_pct,
                    "unique_count": unique_count,
                    "mean": _round_num(non_null.mean()) if not non_null.empty else None,
                    "std": _round_num(non_null.std()) if len(non_null) > 1 else 0.0,
                    "min": _round_num(non_null.min()) if not non_null.empty else None,
                    "q25": _round_num(non_null.quantile(0.25)) if not non_null.empty else None,
                    "median": _round_num(non_null.median()) if not non_null.empty else None,
                    "q75": _round_num(non_null.quantile(0.75)) if not non_null.empty else None,
                    "max": _round_num(non_null.max()) if not non_null.empty else None,
                    "top_values": None,
                }
            )
        else:
            categorical_cols += 1
            counts = series.dropna().astype(str).value_counts().head(5)
            columns.append(
                {
                    "name": str(col),
                    "dtype": "categorical",
                    "missing_count": missing,
                    "missing_pct": missing_pct,
                    "unique_count": unique_count,
                    "top_values": [
                        {"label": str(k), "count": int(v)} for k, v in counts.items()
                    ],
                }
            )

    target_dist: list[dict[str, Any]] = []
    if target_name and target_name in df.columns:
        target_series = df[target_name].dropna()
        if task == "classification" or not pd.api.types.is_numeric_dtype(target_series):
            counts = target_series.astype(str).value_counts().head(12)
            target_dist = [{"label": str(k), "count": int(v)} for k, v in counts.items()]
        elif not target_series.empty:
            hist, bin_edges = np.histogram(target_series.to_numpy(dtype=float), bins=min(8, max(3, int(np.sqrt(len(target_series))))))
            for idx, count in enumerate(hist):
                label = f"{bin_edges[idx]:.1f}–{bin_edges[idx + 1]:.1f}"
                target_dist.append({"label": label, "count": int(count)})

    sample_df = df.head(100).replace({np.nan: None})
    sample_rows = [
        {str(k): (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()}
        for row in sample_df.to_dict(orient="records")
    ]

    duplicate_rows = int(df.duplicated().sum())
    empty_columns = [str(c) for c in df.columns if df[c].isna().all()]
    warnings: list[str] = []
    if duplicate_rows > 0:
        warnings.append(f"Detected {duplicate_rows} duplicate row(s).")
    if total_missing > 0:
        warnings.append(f"Detected {total_missing} missing value(s); median/mode imputation will be applied.")
    if empty_columns:
        warnings.append(f"Empty column(s) found: {', '.join(empty_columns)}.")
    if len(df) < 30:
        warnings.append("Dataset has fewer than 30 rows; evaluation variance may be high.")

    stats = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "total_missing": total_missing,
        "duplicate_rows": duplicate_rows,
        "empty_columns": empty_columns,
        "validation_status": "warnings" if warnings else "valid",
        "validation_warnings": warnings,
        "columns": columns,
        "target_distribution": target_dist,
    }
    return stats, sample_rows


def validate_and_parse_csv(
    raw_bytes: bytes,
    task: str,
    target_column: str | None,
) -> tuple[pd.DataFrame, list[str], str | None]:
    if not raw_bytes or not raw_bytes.strip():
        raise ValidationError("Uploaded CSV file is empty.")
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValidationError(f"Could not parse CSV file: {exc}") from exc

    if df.empty or len(df) < 10:
        raise ValidationError("Dataset must contain at least 10 rows for reliable training.")
    if len(df.columns) < 2:
        raise ValidationError("Dataset must contain at least 2 columns.")

    # Normalize column headers by trimming surrounding whitespace
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ValidationError("Dataset contains duplicate column names.")

    resolved_target: str | None = None
    if task in {"classification", "regression"}:
        if not target_column or not target_column.strip():
            raise ValidationError(f"A target column is required for {task} tasks.")
        resolved_target = target_column.strip()
        if resolved_target not in df.columns:
            raise ValidationError(
                f"Target column '{resolved_target}' not found. Available columns: {', '.join(df.columns)}."
            )
        non_null_targets = df[resolved_target].dropna()
        if non_null_targets.empty:
            raise ValidationError(f"Target column '{resolved_target}' contains only missing values.")
        if task == "classification" and non_null_targets.nunique() < 2:
            raise ValidationError("Classification target must have at least 2 distinct classes.")
        if task == "regression" and not pd.api.types.is_numeric_dtype(non_null_targets):
            raise ValidationError("Regression target column must be numeric.")
        feature_names = [c for c in df.columns if c != resolved_target]
    else:
        if target_column and target_column.strip() in df.columns:
            resolved_target = target_column.strip()
            feature_names = [c for c in df.columns if c != resolved_target]
        else:
            feature_names = list(df.columns)

    if not feature_names:
        raise ValidationError("Dataset must have at least one feature column.")

    return df, feature_names, resolved_target


def compute_baseline_stats(X: pd.DataFrame) -> dict[str, Any]:
    baseline: dict[str, Any] = {}
    for col in X.columns:
        series = X[col]
        if pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            std = float(non_null.std()) if len(non_null) > 1 else 0.0
            baseline[col] = {
                "dtype": "numeric",
                "mean": _round_num(non_null.mean(), 6) if not non_null.empty else 0.0,
                "std": _round_num(std if std > 1e-9 else 1.0, 6),
                "min": _round_num(non_null.min(), 6) if not non_null.empty else 0.0,
                "max": _round_num(non_null.max(), 6) if not non_null.empty else 0.0,
                "median": _round_num(non_null.median(), 6) if not non_null.empty else 0.0,
            }
        else:
            freq = series.dropna().astype(str).value_counts(normalize=True).to_dict()
            baseline[col] = {
                "dtype": "categorical",
                "frequencies": {str(k): round(float(v), 4) for k, v in freq.items()},
            }
    return baseline


def compute_request_drift(
    feature_values: dict[str, Any],
    baseline_stats: dict[str, Any],
    warn_threshold: float,
    high_threshold: float,
) -> tuple[float, list[dict[str, Any]]]:
    feature_drifts: list[dict[str, Any]] = []
    scores: list[float] = []

    for col, stats in baseline_stats.items():
        raw_val = feature_values.get(col)
        if raw_val is None:
            continue
        if stats.get("dtype") == "numeric":
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                score = 1.0
                feature_drifts.append(
                    {
                        "feature": col,
                        "score": score,
                        "status": classify_drift(score, warn_threshold, high_threshold),
                        "baseline_mean": stats.get("mean"),
                        "observed_mean": None,
                    }
                )
                scores.append(score)
                continue
            mean = float(stats.get("mean", 0.0))
            std = max(float(stats.get("std", 1.0)), 1e-6)
            z_shift = abs(val - mean) / std
            # Smoothly scale z-shift to [0, 1]: z=0 -> 0, z=2 -> 0.5, z>=4 -> 1.0
            score = round(min(1.0, z_shift / 4.0), 4)
            feature_drifts.append(
                {
                    "feature": col,
                    "score": score,
                    "status": classify_drift(score, warn_threshold, high_threshold),
                    "baseline_mean": round(mean, 4),
                    "observed_mean": round(val, 4),
                }
            )
            scores.append(score)
        else:
            freqs = stats.get("frequencies", {})
            freq = float(freqs.get(str(raw_val), 0.0))
            score = round(max(0.0, min(1.0, 1.0 - freq)), 4)
            feature_drifts.append(
                {
                    "feature": col,
                    "score": score,
                    "status": classify_drift(score, warn_threshold, high_threshold),
                    "baseline_mean": None,
                    "observed_mean": None,
                }
            )
            scores.append(score)

    overall = round(float(sum(scores) / len(scores)), 4) if scores else 0.0
    return overall, feature_drifts


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_features = [c for c in X.columns if c not in numeric_features]

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )
    if not transformers:
        raise ValidationError("No usable numeric or categorical feature columns found.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_estimator(
    task: str, algorithm: str, params: dict[str, Any], random_state: int
) -> tuple[Any, dict[str, Any]]:
    used_params: dict[str, Any] = {"random_state": random_state}

    if task == "classification":
        if algorithm == "random_forest":
            n_est = max(10, min(500, int(params.get("n_estimators", 100))))
            max_depth = params.get("max_depth")
            md_val = int(max_depth) if max_depth not in (None, "", 0, "auto") else None
            used_params.update({"n_estimators": n_est, "max_depth": md_val if md_val is not None else "auto"})
            return RandomForestClassifier(n_estimators=n_est, max_depth=md_val, random_state=random_state), used_params
        if algorithm == "logistic_regression":
            c_val = max(0.01, min(100.0, float(params.get("C", 1.0))))
            max_iter = max(100, min(2000, int(params.get("max_iter", 500))))
            alpha_val = round(1.0 / c_val, 6)
            used_params.update({"C": c_val, "max_iter": max_iter})
            return LogisticRegression(alpha=alpha_val, max_iter=max_iter, random_state=random_state), used_params
        if algorithm == "decision_tree":
            max_depth = params.get("max_depth")
            md_val = int(max_depth) if max_depth not in (None, "", 0, "auto") else None
            used_params.update({"max_depth": md_val if md_val is not None else "auto"})
            return DecisionTreeClassifier(max_depth=md_val, random_state=random_state), used_params
        if algorithm == "svm":
            c_val = max(0.01, min(100.0, float(params.get("C", 1.0))))
            used_params.update({"C": c_val, "kernel": "rbf"})
            return SVC(C=c_val, kernel="rbf", probability=True, random_state=random_state), used_params
        if algorithm == "gradient_boosting":
            n_est = max(10, min(500, int(params.get("n_estimators", 100))))
            lr = max(0.01, min(1.0, float(params.get("learning_rate", 0.1))))
            used_params.update({"n_estimators": n_est, "learning_rate": lr})
            return GradientBoostingClassifier(n_estimators=n_est, learning_rate=lr, random_state=random_state), used_params

    elif task == "regression":
        if algorithm == "random_forest":
            n_est = max(10, min(500, int(params.get("n_estimators", 100))))
            max_depth = params.get("max_depth")
            md_val = int(max_depth) if max_depth not in (None, "", 0, "auto") else None
            used_params.update({"n_estimators": n_est, "max_depth": md_val if md_val is not None else "auto"})
            return RandomForestRegressor(n_estimators=n_est, max_depth=md_val, random_state=random_state), used_params
        if algorithm == "linear_regression":
            used_params = {"fit_intercept": True}
            return LinearRegression(), used_params
        if algorithm == "decision_tree":
            max_depth = params.get("max_depth")
            md_val = int(max_depth) if max_depth not in (None, "", 0, "auto") else None
            used_params.update({"max_depth": md_val if md_val is not None else "auto"})
            return DecisionTreeRegressor(max_depth=md_val, random_state=random_state), used_params
        if algorithm == "ridge":
            alpha = max(0.001, min(1000.0, float(params.get("alpha", 1.0))))
            used_params.update({"alpha": alpha})
            return Ridge(alpha=alpha, random_state=random_state), used_params
        if algorithm == "gradient_boosting":
            n_est = max(10, min(500, int(params.get("n_estimators", 100))))
            lr = max(0.01, min(1.0, float(params.get("learning_rate", 0.1))))
            used_params.update({"n_estimators": n_est, "learning_rate": lr})
            return GradientBoostingRegressor(n_estimators=n_est, learning_rate=lr, random_state=random_state), used_params

    elif task == "anomaly_detection":
        if algorithm == "isolation_forest":
            n_est = max(20, min(500, int(params.get("n_estimators", 100))))
            contamination = max(0.01, min(0.49, float(params.get("contamination", 0.08))))
            used_params.update({"n_estimators": n_est, "contamination": contamination})
            return IsolationForest(n_estimators=n_est, contamination=contamination, random_state=random_state), used_params
        if algorithm == "local_outlier_factor":
            n_neighbors = max(5, min(50, int(params.get("n_neighbors", 20))))
            contamination = max(0.01, min(0.49, float(params.get("contamination", 0.08))))
            used_params = {"n_neighbors": n_neighbors, "contamination": contamination, "novelty": True}
            return LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination, novelty=True), used_params
        if algorithm == "one_class_svm":
            nu = max(0.01, min(0.49, float(params.get("nu", 0.08))))
            used_params = {"nu": nu, "kernel": "rbf"}
            return OneClassSVM(nu=nu, kernel="rbf"), used_params

    raise ValidationError(
        f"Unsupported algorithm '{algorithm}' for task '{task}'. "
        f"Options: {', '.join(ALLOWED_ALGORITHMS.get(task, {}).keys())}."
    )


def _extract_feature_importances(pipeline: Pipeline, original_features: list[str]) -> list[dict[str, Any]]:
    try:
        preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]
        names = list(preprocessor.get_feature_names_out())
        raw_weights: np.ndarray | None = None
        if hasattr(model, "feature_importances_"):
            raw_weights = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=float)
            raw_weights = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

        if raw_weights is None or len(raw_weights) != len(names):
            return []

        total = float(raw_weights.sum())
        if total <= 0:
            return []
        normalized = raw_weights / total

        # Map transformed names back to clean labels
        items = [
            {"feature": n.replace("num__", "").replace("cat__", ""), "importance": round(float(w), 4)}
            for n, w in zip(names, normalized)
        ]
        items.sort(key=lambda x: x["importance"], reverse=True)
        return items[:10]
    except Exception:
        return [{"feature": f, "importance": round(1.0 / max(len(original_features), 1), 4)} for f in original_features[:5]]


class ModelCache:
    """Bounded LRU cache for loaded joblib pipelines."""

    def __init__(self, max_size: int = 16) -> None:
        self.max_size = max_size
        self._cache: OrderedDict[tuple[str, str], Pipeline] = OrderedDict()

    def get(self, model_id: str, artifact_path: str) -> Pipeline:
        key = (model_id, artifact_path)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        pipeline = joblib.load(artifact_path)
        self._cache[key] = pipeline
        if len(self._cache) > self.max_size:
            self._cache.popitem(last=False)
        return pipeline


class MLOpsEngine:
    """Core service orchestrating datasets, scikit-learn training, serving, and drift monitoring."""

    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db
        self.cache = ModelCache(max_size=settings.model_cache_size)

    def ingest_dataset(
        self,
        raw_bytes: bytes,
        name: str,
        task: str,
        target_column: str | None = None,
        source: str = "upload",
    ) -> dict[str, Any]:
        if task not in ALLOWED_ALGORITHMS:
            raise ValidationError(f"Unsupported task type: {task}")
        if len(raw_bytes) > self.settings.max_upload_bytes:
            raise ValidationError(
                f"File exceeds maximum allowed size of {self.settings.max_upload_mb} MB."
            )

        df, feature_names, resolved_target = validate_and_parse_csv(raw_bytes, task, target_column)
        clean_name = name.strip() or "dataset"
        version = self.db.next_dataset_version(clean_name)
        dataset_id = f"{_slugify(clean_name)}-v{version}-{uuid.uuid4().hex[:6]}"
        checksum = hashlib.sha256(raw_bytes).hexdigest()

        self.settings.datasets_dir.mkdir(parents=True, exist_ok=True)
        file_path = self.settings.datasets_dir / f"{dataset_id}.csv"
        file_path.write_bytes(raw_bytes)

        stats, sample_rows = compute_dataset_stats(df, resolved_target, task)
        record = {
            "id": dataset_id,
            "name": clean_name,
            "version": version,
            "task": task,
            "target_name": resolved_target,
            "row_count": int(len(df)),
            "column_count": int(len(df.columns)),
            "feature_names": feature_names,
            "stats": stats,
            "sample_rows": sample_rows,
            "file_path": str(file_path),
            "checksum_sha256": checksum,
            "source": source,
            "created_at": utc_now_iso(),
        }
        self.db.insert_dataset(record)
        return record

    def train_model(
        self,
        dataset_id: str,
        model_name: str,
        task: str,
        algorithm: str | None = None,
        hyperparameters: dict[str, Any] | None = None,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> dict[str, Any]:
        dataset = self.db.get_dataset(dataset_id)
        if not dataset:
            raise LookupError(f"Dataset '{dataset_id}' not found.")
        if task not in ALLOWED_ALGORITHMS:
            raise ValidationError(f"Unsupported task type: {task}")

        selected_algo = (algorithm or DEFAULT_ALGORITHM[task]).strip().lower()
        if selected_algo not in ALLOWED_ALGORITHMS[task]:
            raise ValidationError(
                f"Algorithm '{selected_algo}' is not valid for '{task}'. "
                f"Valid choices: {', '.join(ALLOWED_ALGORITHMS[task].keys())}."
            )

        file_path = Path(dataset["file_path"])
        if not file_path.exists():
            raise LookupError("Dataset CSV file is missing from storage.")

        df = pd.read_csv(file_path)
        feature_names: list[str] = dataset["feature_names"]
        target_name: str | None = dataset["target_name"]

        X = df[feature_names].copy()
        baseline_stats = compute_baseline_stats(X)
        preprocessor = _build_preprocessor(X)
        estimator, used_params = _build_estimator(
            task, selected_algo, hyperparameters or {}, random_state
        )
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])

        start = time.perf_counter()
        metrics: dict[str, float] = {}

        if task in {"classification", "regression"}:
            if not target_name or target_name not in df.columns:
                raise ValidationError(
                    f"Dataset '{dataset['name']}' does not have a valid target column for {task}."
                )
            valid_mask = df[target_name].notna()
            X = X.loc[valid_mask]
            y = df.loc[valid_mask, target_name]

            if len(X) < 10:
                raise ValidationError("Need at least 10 non-null target rows to train.")

            stratify = None
            if task == "classification":
                y_counts = y.value_counts()
                if y_counts.min() >= 2 and len(y_counts) >= 2:
                    stratify = y
                try:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=random_state, stratify=stratify
                    )
                except ValueError:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=random_state
                    )
            else:
                if not pd.api.types.is_numeric_dtype(y):
                    raise ValidationError("Regression target column must be numeric.")
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state
                )

            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)

            if task == "classification":
                metrics = {
                    "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                    "f1_weighted": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
                    "precision_weighted": round(
                        float(precision_score(y_test, preds, average="weighted", zero_division=0)), 4
                    ),
                    "recall_weighted": round(
                        float(recall_score(y_test, preds, average="weighted", zero_division=0)), 4
                    ),
                }
            else:
                mse = float(mean_squared_error(y_test, preds))
                rmse = math.sqrt(mse)
                metrics = {
                    "r2": round(float(r2_score(y_test, preds)), 4),
                    "mse": round(mse, 4),
                    "rmse": round(float(rmse), 4),
                    "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                }
        else:
            pipeline.fit(X)
            preds = pipeline.predict(X)
            outlier_rate = float(np.mean(preds == -1))
            metrics = {
                "outlier_rate": round(outlier_rate, 4),
                "anomaly_count": float(int(np.sum(preds == -1))),
                "normal_count": float(int(np.sum(preds == 1))),
            }
            if hasattr(pipeline.named_steps["model"], "decision_function"):
                scores = pipeline.decision_function(X)
                metrics["mean_decision_score"] = round(float(np.mean(scores)), 4)
                metrics["std_decision_score"] = round(float(np.std(scores)), 4)

        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        used_params["test_size"] = test_size

        version = self.db.next_model_version(model_name.strip())
        model_id = f"{_slugify(model_name)}-v{version}-{uuid.uuid4().hex[:6]}"
        self.settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = self.settings.artifacts_dir / f"{model_id}.joblib"
        joblib.dump(pipeline, artifact_path)

        feature_importances = _extract_feature_importances(pipeline, feature_names)
        now = utc_now_iso()
        algo_label = ALLOWED_ALGORITHMS[task][selected_algo]

        model_record = {
            "id": model_id,
            "model_name": model_name.strip(),
            "version": version,
            "dataset_id": dataset["id"],
            "dataset_name": dataset["name"],
            "dataset_version": dataset["version"],
            "task": task,
            "algorithm": algo_label,
            "hyperparameters": used_params,
            "metrics": metrics,
            "feature_names": feature_names,
            "feature_importances": feature_importances,
            "baseline_stats": baseline_stats,
            "artifact_path": str(artifact_path),
            "status": "staging",
            "created_at": now,
        }
        experiment_record = {
            "id": f"exp-{uuid.uuid4().hex[:8]}",
            "model_id": model_id,
            "model_name": model_name.strip(),
            "model_version": version,
            "dataset_id": dataset["id"],
            "dataset_name": dataset["name"],
            "dataset_version": dataset["version"],
            "task": task,
            "algorithm": algo_label,
            "parameters": used_params,
            "metrics": metrics,
            "duration_ms": duration_ms,
            "status": "completed",
            "error_message": None,
            "created_at": now,
        }
        self.db.insert_model_and_experiment(model_record, experiment_record)
        return model_record

    def predict(
        self,
        features: list[float | int | str] | dict[str, float | int | str],
        model_id: str | None = None,
    ) -> dict[str, Any]:
        deployment = self.db.get_active_deployment_for_model(model_id)
        target_model_id = model_id or (deployment["model_id"] if deployment else None)
        if not target_model_id:
            raise LookupError("No active model deployment found. Deploy a model first.")

        model = self.db.get_model(target_model_id)
        if not model:
            raise LookupError(f"Model '{target_model_id}' not found.")

        feature_names: list[str] = model["feature_names"]
        if isinstance(features, list):
            if len(features) != len(feature_names):
                self.db.insert_prediction_log(
                    {
                        "deployment_id": deployment["id"] if deployment else None,
                        "model_id": model["id"],
                        "input": features,
                        "prediction_value": "error",
                        "latency_ms": 0.0,
                        "drift_score": 0.0,
                        "feature_drift": [],
                        "status_code": 422,
                        "error_message": f"Expected {len(feature_names)} features ({', '.join(feature_names)}), got {len(features)}.",
                        "created_at": utc_now_iso(),
                    }
                )
                raise ValidationError(
                    f"Expected {len(feature_names)} features ({', '.join(feature_names)}), got {len(features)}."
                )
            feature_dict = dict(zip(feature_names, features))
        else:
            missing = [f for f in feature_names if f not in features]
            if missing:
                self.db.insert_prediction_log(
                    {
                        "deployment_id": deployment["id"] if deployment else None,
                        "model_id": model["id"],
                        "input": features,
                        "prediction_value": "error",
                        "latency_ms": 0.0,
                        "drift_score": 0.0,
                        "feature_drift": [],
                        "status_code": 422,
                        "error_message": f"Missing required features: {', '.join(missing)}.",
                        "created_at": utc_now_iso(),
                    }
                )
                raise ValidationError(f"Missing required features: {', '.join(missing)}.")
            feature_dict = {f: features[f] for f in feature_names}

        artifact_path = Path(model["artifact_path"])
        if not artifact_path.exists():
            raise LookupError("Model artifact file is missing from storage.")

        start = time.perf_counter()
        pipeline = self.cache.get(model["id"], str(artifact_path))
        frame = pd.DataFrame([feature_dict])

        raw_pred = pipeline.predict(frame)[0]
        if isinstance(raw_pred, np.generic):
            pred_value: Any = raw_pred.item()
        else:
            pred_value = raw_pred

        if model["task"] == "anomaly_detection":
            pred_output: str | int | float = "anomaly" if pred_value == -1 else "normal"
        elif isinstance(pred_value, float):
            pred_output = round(pred_value, 4)
        else:
            pred_output = pred_value

        probabilities: dict[str, float] | None = None
        if model["task"] == "classification" and hasattr(pipeline, "predict_proba"):
            try:
                probs = pipeline.predict_proba(frame)[0]
                classes = pipeline.classes_
                probabilities = {
                    str(cls): round(float(p), 4) for cls, p in zip(classes, probs)
                }
            except Exception:
                probabilities = None

        anomaly_score: float | None = None
        if model["task"] == "anomaly_detection" and hasattr(pipeline, "decision_function"):
            try:
                anomaly_score = round(float(pipeline.decision_function(frame)[0]), 4)
            except Exception:
                anomaly_score = None

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        drift_score, feature_drift = compute_request_drift(
            feature_dict,
            model["baseline_stats"],
            self.settings.drift_warn_threshold,
            self.settings.drift_high_threshold,
        )
        drift_status = classify_drift(
            drift_score, self.settings.drift_warn_threshold, self.settings.drift_high_threshold
        )

        self.db.insert_prediction_log(
            {
                "deployment_id": deployment["id"] if deployment else None,
                "model_id": model["id"],
                "input": feature_dict,
                "prediction_value": str(pred_output),
                "latency_ms": latency_ms,
                "drift_score": drift_score,
                "feature_drift": feature_drift,
                "status_code": 200,
                "error_message": None,
                "created_at": utc_now_iso(),
            }
        )

        return {
            "prediction": pred_output,
            "model_id": model["id"],
            "model_name": model["model_name"],
            "model_version": model["version"],
            "latency_ms": latency_ms,
            "drift_score": drift_score,
            "drift_status": drift_status,
            "probabilities": probabilities,
            "anomaly_score": anomaly_score,
            "feature_drift": feature_drift,
        }

    def monitoring_summary(self) -> dict[str, Any]:
        logs = self.db.list_prediction_logs(limit=500)
        total = len(logs)
        errors = sum(1 for item in logs if item["status_code"] >= 400)
        ok_logs = [item for item in logs if item["status_code"] < 400]

        latencies = sorted(item["latency_ms"] for item in ok_logs)
        mean_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        p50_idx = min(len(latencies) - 1, int(0.50 * len(latencies))) if latencies else 0
        p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies))) if latencies else 0
        p99_idx = min(len(latencies) - 1, int(0.99 * len(latencies))) if latencies else 0
        p50_latency = round(latencies[p50_idx], 2) if latencies else 0.0
        p95_latency = round(latencies[p95_idx], 2) if latencies else 0.0
        p99_latency = round(latencies[p99_idx], 2) if latencies else 0.0

        drift_values = [item["drift_score"] for item in ok_logs[:100]]
        mean_drift = round(sum(drift_values) / len(drift_values), 4) if drift_values else 0.0
        drift_status = classify_drift(
            mean_drift, self.settings.drift_warn_threshold, self.settings.drift_high_threshold
        )

        dist_counter = Counter(item["prediction_value"] for item in ok_logs)
        prediction_distribution = [
            {"label": label, "count": int(count)}
            for label, count in dist_counter.most_common(12)
        ]

        # Aggregate time-series buckets by HH:MM
        buckets: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"requests": 0, "latency_sum": 0.0, "errors": 0}
        )
        for item in reversed(logs):
            ts = item["created_at"]
            label = ts[11:16] if len(ts) >= 16 else ts
            buckets[label]["requests"] += 1
            buckets[label]["latency_sum"] += item["latency_ms"]
            if item["status_code"] >= 400:
                buckets[label]["errors"] += 1

        series = [
            {
                "label": label,
                "requests": data["requests"],
                "latency_ms": round(data["latency_sum"] / max(data["requests"], 1), 2),
                "errors": data["errors"],
            }
            for label, data in list(buckets.items())[-12:]
        ]

        # Per-feature drift averages over recent successful inferences
        feat_scores: dict[str, list[float]] = defaultdict(list)
        feat_obs: dict[str, list[float]] = defaultdict(list)
        feat_base: dict[str, float | None] = {}
        for item in ok_logs[:100]:
            for fd in item.get("feature_drift", []):
                name = fd["feature"]
                feat_scores[name].append(float(fd["score"]))
                if fd.get("observed_mean") is not None:
                    feat_obs[name].append(float(fd["observed_mean"]))
                if name not in feat_base:
                    feat_base[name] = fd.get("baseline_mean")

        feature_drifts = []
        for name, score_list in feat_scores.items():
            avg_score = round(sum(score_list) / len(score_list), 4)
            obs_mean = round(sum(feat_obs[name]) / len(feat_obs[name]), 4) if feat_obs[name] else None
            feature_drifts.append(
                {
                    "feature": name,
                    "score": avg_score,
                    "status": classify_drift(
                        avg_score, self.settings.drift_warn_threshold, self.settings.drift_high_threshold
                    ),
                    "baseline_mean": feat_base.get(name),
                    "observed_mean": obs_mean,
                }
            )
        feature_drifts.sort(key=lambda x: x["score"], reverse=True)

        recent_logs = [
            {
                "id": item["id"],
                "model_id": item["model_id"],
                "prediction_value": item["prediction_value"],
                "latency_ms": item["latency_ms"],
                "drift_score": item["drift_score"],
                "status_code": item["status_code"],
                "error_message": item["error_message"],
                "created_at": item["created_at"],
            }
            for item in logs[:20]
        ]

        return {
            "request_count": total,
            "error_count": errors,
            "error_rate": round((errors / total) * 100.0, 2) if total else 0.0,
            "latency_ms": mean_latency,
            "p50_latency_ms": p50_latency,
            "p95_latency_ms": p95_latency,
            "p99_latency_ms": p99_latency,
            "drift_score": mean_drift,
            "drift_status": drift_status,
            "prediction_distribution": prediction_distribution,
            "series": series,
            "feature_drifts": feature_drifts,
            "recent_logs": recent_logs,
        }

    def analyze_dataset(self, dataset_id: str) -> dict[str, Any]:
        ds = self.db.get_dataset(dataset_id)
        if not ds:
            raise LookupError(f"Dataset '{dataset_id}' not found.")
        stats = ds.get("stats") or {}
        duplicates = int(stats.get("duplicate_rows", 0))
        missing = int(stats.get("total_missing", 0))
        empty_cols: list[str] = list(stats.get("empty_columns", []))
        row_count = int(ds["row_count"])

        score = 100
        recs: list[dict[str, str]] = []
        if empty_cols:
            score -= min(30, 15 * len(empty_cols))
            recs.append({
                "severity": "high",
                "category": "Empty columns",
                "message": f"Columns contain only null values: {', '.join(empty_cols)}.",
                "action": "Drop empty columns before training to reduce noise.",
            })
        if missing > 0:
            ratio = missing / max(row_count * max(len(ds["feature_names"]), 1), 1)
            score -= min(25, int(ratio * 100) + 5)
            recs.append({
                "severity": "warning",
                "category": "Missing values",
                "message": f"Found {missing} missing cell(s) across the dataset.",
                "action": "Pipeline applies median imputation (numeric) and mode imputation (categorical).",
            })
        if duplicates > 0:
            score -= min(20, max(5, int((duplicates / max(row_count, 1)) * 100)))
            recs.append({
                "severity": "warning",
                "category": "Duplicates",
                "message": f"Detected {duplicates} duplicate row(s).",
                "action": "Review duplicates to prevent train/test data leakage.",
            })
        if row_count < 50:
            score -= 10
            recs.append({
                "severity": "info",
                "category": "Sample size",
                "message": f"Dataset has {row_count} rows, which is relatively small.",
                "action": "Prefer simpler regularized models (LogisticRegression / Ridge) or add more data.",
            })
        target_dist = stats.get("target_distribution") or []
        if ds["task"] == "classification" and len(target_dist) >= 2:
            counts = [int(item.get("count", 0)) for item in target_dist]
            if min(counts) > 0 and max(counts) / min(counts) >= 2.5:
                score -= 10
                recs.append({
                    "severity": "warning",
                    "category": "Class imbalance",
                    "message": "Largest class is more than 2.5× the smallest class.",
                    "action": "Evaluate with weighted F1/precision/recall instead of accuracy alone.",
                })
        if not recs:
            recs.append({
                "severity": "info",
                "category": "Ready for training",
                "message": "No duplicates, missing values, or empty columns detected.",
                "action": "Run AutoML to benchmark all supported algorithms on this dataset version.",
            })

        return {
            "dataset_id": ds["id"],
            "dataset_name": ds["name"],
            "version": ds["version"],
            "quality_score": max(0, min(100, score)),
            "duplicate_rows": duplicates,
            "total_missing": missing,
            "empty_columns": empty_cols,
            "recommendations": recs,
        }

    def run_automl(
        self,
        dataset_id: str,
        model_prefix: str,
        task: str,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> dict[str, Any]:
        if task not in ALLOWED_ALGORITHMS:
            raise ValidationError(f"Unsupported task type: {task}")
        algos = list(ALLOWED_ALGORITHMS[task].keys())
        leaderboard: list[dict[str, Any]] = []
        experiments = self.db.list_experiments()
        dur_by_model = {e["model_id"]: e["duration_ms"] for e in experiments if e.get("model_id")}

        for algo in algos:
            model_name = f"{model_prefix.strip()}-{algo.replace('_', '-')}"
            model = self.train_model(
                dataset_id=dataset_id,
                model_name=model_name,
                task=task,
                algorithm=algo,
                test_size=test_size,
                random_state=random_state,
            )
            metrics = model["metrics"]
            if task == "classification":
                score = float(metrics.get("f1_weighted", metrics.get("accuracy", 0.0)))
            elif task == "regression":
                score = float(metrics.get("r2", 0.0))
            else:
                # For anomaly detection, prefer models closest to realistic ~0.08 outlier rate
                score = round(1.0 - abs(float(metrics.get("outlier_rate", 0.0)) - 0.08), 4)
            # Fetch fresh duration from experiments
            exp_rows = self.db.list_experiments()
            duration = next(
                (float(e["duration_ms"]) for e in exp_rows if e["model_id"] == model["id"]),
                dur_by_model.get(model["id"], 0.0),
            )
            leaderboard.append({
                "model_id": model["id"],
                "model_name": model["model_name"],
                "version": model["version"],
                "algorithm": model["algorithm"],
                "metrics": metrics,
                "score": round(score, 4),
                "duration_ms": duration,
            })

        leaderboard.sort(key=lambda item: item["score"], reverse=True)
        winner = leaderboard[0]
        self.db.log_activity(
            "automl_completed",
            "dataset",
            dataset_id,
            {"task": task, "best_model_id": winner["model_id"], "best_algorithm": winner["algorithm"], "best_score": winner["score"]},
        )
        return {
            "dataset_id": dataset_id,
            "task": task,
            "best_model_id": winner["model_id"],
            "best_algorithm": winner["algorithm"],
            "best_score": winner["score"],
            "leaderboard": leaderboard,
        }

    def predict_ab(
        self,
        model_a_id: str,
        model_b_id: str,
        features: list[float | int | str] | dict[str, float | int | str],
    ) -> dict[str, Any]:
        res_a = self.predict(features=features, model_id=model_a_id)
        res_b = self.predict(features=features, model_id=model_b_id)
        agreement = str(res_a["prediction"]) == str(res_b["prediction"])
        self.db.log_activity(
            "ab_test",
            "model",
            f"{model_a_id}:{model_b_id}",
            {"agreement": agreement},
        )
        return {
            "model_a": res_a,
            "model_b": res_b,
            "agreement": agreement,
        }

    def retrain_on_drift(self, model_id: str | None = None, force: bool = False) -> dict[str, Any]:
        summary = self.monitoring_summary()
        drift_score = float(summary["drift_score"])
        if not force and drift_score < self.settings.drift_warn_threshold:
            raise ValidationError(
                f"Current drift score ({drift_score:.3f}) is below warning threshold "
                f"({self.settings.drift_warn_threshold:.2f}). Use force=true to retrain anyway."
            )
        deployment = self.db.get_active_deployment_for_model(model_id)
        target_id = model_id or (deployment["model_id"] if deployment else None)
        if not target_id:
            raise LookupError("No active model found to retrain.")
        base_model = self.db.get_model(target_id)
        if not base_model:
            raise LookupError(f"Model '{target_id}' not found.")

        algo_key = next(
            (k for k, label in ALLOWED_ALGORITHMS[base_model["task"]].items() if label == base_model["algorithm"]),
            DEFAULT_ALGORITHM[base_model["task"]],
        )
        retrained = self.train_model(
            dataset_id=base_model["dataset_id"],
            model_name=base_model["model_name"],
            task=base_model["task"],
            algorithm=algo_key,
            hyperparameters=base_model.get("hyperparameters", {}),
            random_state=42,
        )
        self.db.log_activity(
            "drift_retrain",
            "model",
            retrained["id"],
            {"previous_model_id": base_model["id"], "drift_score": drift_score, "forced": force},
        )
        return retrained

    def insights_summary(self) -> dict[str, Any]:
        datasets = self.db.list_datasets()
        models = self.db.list_models()
        experiments = self.db.list_experiments()
        deployments = self.db.list_deployments()
        monitoring = self.monitoring_summary()

        active_deps = [d for d in deployments if d["status"] == "active"]
        highlights: list[str] = [
            f"{len(datasets)} versioned dataset(s), {len(experiments)} tracked experiment(s), and {len(models)} registered model(s) persisted in SQLite.",
        ]
        warnings: list[str] = []
        next_actions: list[str] = []

        if active_deps:
            dep = active_deps[0]
            highlights.append(
                f"Active serving endpoint {dep['endpoint']} is running {dep['model_name']} v{dep['model_version']}."
            )
        else:
            warnings.append("No active deployment is currently serving /predict.")
            next_actions.append("Deploy a registered model version from the Models or Deployments page.")

        if monitoring["drift_status"] == "high":
            warnings.append(
                f"High statistical data drift detected ({monitoring['drift_score']:.3f}). Note: drift indicates input shift, not confirmed accuracy degradation without ground-truth labels."
            )
            next_actions.append("Trigger Retrain on Drift from Monitoring or inspect shifted feature baselines.")
        elif monitoring["drift_status"] == "moderate":
            warnings.append(
                f"Moderate input drift ({monitoring['drift_score']:.3f}) observed across recent predictions."
            )
            next_actions.append("Compare baseline vs live feature distributions on the Monitoring page.")
        else:
            highlights.append(
                f"Input drift score is healthy ({monitoring['drift_score']:.3f}) with p95 latency {monitoring['p95_latency_ms']:.1f} ms."
            )

        if monitoring["error_count"] > 0:
            warnings.append(
                f"{monitoring['error_count']} failed inference request(s) ({monitoring['error_rate']:.1f}% error rate)."
            )
            next_actions.append("Inspect recent inference logs for malformed payloads or feature count mismatches.")

        if not next_actions:
            next_actions.append("Run AutoML on another dataset version to benchmark all available algorithms.")

        headline = (
            "Attention required: elevated input drift or errors detected."
            if warnings
            else "All ML lifecycle pipelines and endpoints are operating normally."
        )
        return {
            "headline": headline,
            "highlights": highlights,
            "warnings": warnings,
            "next_actions": next_actions,
            "source": "deterministic_analytics",
        }

    def system_info(self) -> dict[str, Any]:
        db_size_kb = round(self.settings.db_path.stat().st_size / 1024.0, 2) if self.settings.db_path.exists() else 0.0
        gpu_available = False
        try:
            import torch  # type: ignore[import-not-found]
            gpu_available = bool(torch.cuda.is_available())
        except Exception:
            gpu_available = False

        return {
            "python_version": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
            "cpu_count": os.cpu_count() or 1,
            "gpu_available": gpu_available,
            "db_size_kb": db_size_kb,
            "sklearn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "api_key_required": bool(self.settings.api_key),
            "cors_mode": "wildcard" if "*" in self.settings.cors_origins else "restricted",
        }

    def simulate_traffic(
        self, model_id: str | None = None, count: int = 12, drift_multiplier: float = 0.0
    ) -> list[dict[str, Any]]:
        deployment = self.db.get_active_deployment_for_model(model_id)
        target_model_id = model_id or (deployment["model_id"] if deployment else None)
        if not target_model_id:
            raise LookupError("No active model deployment found.")
        model = self.db.get_model(target_model_id)
        if not model:
            raise LookupError(f"Model '{target_model_id}' not found.")

        rng = np.random.default_rng()
        baseline: dict[str, Any] = model["baseline_stats"]
        results: list[dict[str, Any]] = []
        for _ in range(count):
            sample: dict[str, float | int | str] = {}
            for feature in model["feature_names"]:
                stats = baseline.get(feature, {})
                if stats.get("dtype") == "numeric":
                    mean = float(stats.get("mean", 0.0))
                    std = max(float(stats.get("std", 1.0)), 1e-4)
                    val = rng.normal(loc=mean + (drift_multiplier * std), scale=std * 0.6)
                    sample[feature] = round(float(val), 4)
                else:
                    freqs = stats.get("frequencies", {"unknown": 1.0})
                    keys = list(freqs.keys())
                    weights = np.array(list(freqs.values()), dtype=float)
                    weights = weights / max(weights.sum(), 1e-6)
                    sample[feature] = str(rng.choice(keys, p=weights))
            results.append(self.predict(sample, model_id=model["id"]))
        return results

    def seed_defaults_if_empty(self) -> None:
        if self.db.count_rows("datasets") > 0:
            return

        # 1. Seed Iris classification dataset
        iris = load_iris(as_frame=True)
        iris_df = iris.frame.copy()
        iris_df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "target"]
        iris_df["species"] = iris_df["target"].map(
            {i: str(name) for i, name in enumerate(iris.target_names)}
        )
        iris_df = iris_df.drop(columns=["target"])
        iris_ds = self.ingest_dataset(
            iris_df.to_csv(index=False).encode("utf-8"),
            name="iris-species",
            task="classification",
            target_column="species",
            source="seeded",
        )

        # 2. Seed Diabetes regression dataset
        diabetes = load_diabetes(as_frame=True)
        diab_df = diabetes.frame.copy()
        diab_df = diab_df[["age", "bmi", "bp", "s1", "s2", "s3", "target"]].rename(
            columns={"target": "progression"}
        )
        self.ingest_dataset(
            diab_df.to_csv(index=False).encode("utf-8"),
            name="diabetes-progression",
            task="regression",
            target_column="progression",
            source="seeded",
        )

        # 3. Seed deterministic Sensor Anomaly dataset
        rng = np.random.default_rng(42)
        normal = rng.normal(loc=[55.0, 2.4, 101.2, 12.0], scale=[3.2, 0.35, 1.5, 1.1], size=(180, 4))
        outliers = rng.normal(loc=[78.0, 5.2, 112.0, 21.5], scale=[2.5, 0.6, 2.2, 1.8], size=(12, 4))
        sensor_df = pd.DataFrame(
            np.vstack([normal, outliers]),
            columns=["temperature", "vibration", "pressure", "current"],
        ).round(3)
        self.ingest_dataset(
            sensor_df.to_csv(index=False).encode("utf-8"),
            name="sensor-anomalies",
            task="anomaly_detection",
            target_column=None,
            source="seeded",
        )

        # Train & deploy baseline Iris model so the platform is immediately live
        baseline_model = self.train_model(
            dataset_id=iris_ds["id"],
            model_name="iris-species-classifier",
            task="classification",
            algorithm="random_forest",
            hyperparameters={"n_estimators": 100},
            test_size=0.2,
            random_state=42,
        )
        self.db.upsert_deployment(
            deployment_id=f"dep-{uuid.uuid4().hex[:8]}",
            model_id=baseline_model["id"],
            model_name=baseline_model["model_name"],
            model_version=baseline_model["version"],
            endpoint="/predict",
        )

        # Seed initial baseline prediction telemetry across recent timestamps
        sample_inputs = [
            [5.1, 3.5, 1.4, 0.2],
            [6.4, 3.2, 4.5, 1.5],
            [6.9, 3.1, 5.4, 2.1],
            [5.0, 3.4, 1.5, 0.2],
            [5.9, 3.0, 4.2, 1.5],
            [6.7, 3.0, 5.2, 2.3],
        ]
        for idx, vec in enumerate(sample_inputs):
            self.predict(vec, model_id=baseline_model["id"])
        # Backdate seeded timestamps slightly so charts show a clean progression
        base_time = datetime.now(timezone.utc)
        with self.db.connect() as conn:
            rows = conn.execute("SELECT id FROM prediction_logs ORDER BY id ASC").fetchall()
            for offset, row in enumerate(rows):
                ts = (base_time - timedelta(minutes=(len(rows) - offset) * 4)).replace(microsecond=0)
                conn.execute(
                    "UPDATE prediction_logs SET created_at = ? WHERE id = ?",
                    (ts.isoformat().replace("+00:00", "Z"), row["id"]),
                )
