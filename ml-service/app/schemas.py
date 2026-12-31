from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

TaskType = Literal["classification", "regression", "anomaly_detection"]
ModelStatus = Literal["staging", "production", "archived", "ready", "deployed"]
DeploymentStatus = Literal["active", "inactive"]


class ServiceHealth(BaseModel):
    status: str
    datasets: int
    models: int
    active_deployments: int
    request_count: int
    api_key_required: bool = False


class ColumnProfile(BaseModel):
    name: str
    dtype: Literal["numeric", "categorical"]
    missing_count: int
    missing_pct: float
    unique_count: int
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    max: float | None = None
    top_values: list[dict[str, Any]] | None = None


class DatasetStats(BaseModel):
    row_count: int
    column_count: int
    numeric_columns: int
    categorical_columns: int
    total_missing: int
    duplicate_rows: int = 0
    empty_columns: list[str] = Field(default_factory=list)
    validation_status: Literal["valid", "warnings"] = "valid"
    validation_warnings: list[str] = Field(default_factory=list)
    columns: list[ColumnProfile]
    target_distribution: list[dict[str, Any]] = Field(default_factory=list)


class DatasetRecommendation(BaseModel):
    severity: Literal["info", "warning", "high"]
    category: str
    message: str
    action: str


class DatasetAnalysis(BaseModel):
    dataset_id: str
    dataset_name: str
    version: int
    quality_score: int
    duplicate_rows: int
    total_missing: int
    empty_columns: list[str]
    recommendations: list[DatasetRecommendation]


class AutoMLRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1)
    model_prefix: str = Field(..., min_length=2, max_length=100)
    task: TaskType
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    random_state: int = Field(default=42, ge=0, le=999999)


class AutoMLCandidate(BaseModel):
    model_id: str
    model_name: str
    version: int
    algorithm: str
    metrics: dict[str, float]
    score: float
    duration_ms: float


class AutoMLResult(BaseModel):
    dataset_id: str
    task: TaskType
    best_model_id: str
    best_algorithm: str
    best_score: float
    leaderboard: list[AutoMLCandidate]


class ABPredictRequest(BaseModel):
    model_a_id: str = Field(..., min_length=1)
    model_b_id: str = Field(..., min_length=1)
    features: list[float | int | str] | dict[str, float | int | str]


class ABPredictResponse(BaseModel):
    model_a: PredictionResult
    model_b: PredictionResult
    agreement: bool


class ActivityLogEntry(BaseModel):
    id: int
    action: str
    resource_type: str
    resource_id: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class SystemInfo(BaseModel):
    python_version: str
    platform: str
    cpu_count: int
    gpu_available: bool
    db_size_kb: float
    sklearn_version: str
    pandas_version: str
    numpy_version: str
    api_key_required: bool
    cors_mode: str


class InsightsSummary(BaseModel):
    headline: str
    highlights: list[str]
    warnings: list[str]
    next_actions: list[str]
    source: str = "deterministic_analytics"


class RetrainRequest(BaseModel):
    model_id: str | None = None
    force: bool = False


class DatasetRecord(BaseModel):
    id: str
    name: str
    task: TaskType
    version: int
    row_count: int
    column_count: int
    feature_names: list[str]
    target_name: str | None = None
    created_at: str
    source: str
    checksum_sha256: str | None = None
    stats: DatasetStats | None = None
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)


class TrainRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=2, max_length=120)
    task: TaskType
    algorithm: str | None = None
    hyperparameters: dict[str, int | float | str | bool] = Field(default_factory=dict)
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    random_state: int = Field(default=42, ge=0, le=999999)


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float


class ModelRecord(BaseModel):
    id: str
    model_name: str
    dataset_id: str
    dataset_name: str
    dataset_version: int
    version: int
    task: TaskType
    algorithm: str
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float]
    feature_importances: list[FeatureImportanceItem] = Field(default_factory=list)
    confusion_matrix: list[list[int]] | None = None
    class_labels: list[str] | None = None
    status: str
    created_at: str
    feature_names: list[str]
    baseline_stats: dict[str, Any] = Field(default_factory=dict)


class ModelStatusUpdate(BaseModel):
    status: Literal["staging", "production", "archived"]


class ExperimentRecord(BaseModel):
    id: str
    model_id: str | None = None
    model_name: str
    model_version: int
    dataset_id: str
    dataset_name: str
    dataset_version: int
    task: TaskType
    algorithm: str
    parameters: dict[str, Any]
    metrics: dict[str, float]
    duration_ms: float
    status: str = "completed"
    error_message: str | None = None
    created_at: str


class DeploymentCreate(BaseModel):
    model_id: str = Field(..., min_length=1)
    endpoint: str = Field(default="/predict", min_length=1, max_length=120)


class DeploymentUpdate(BaseModel):
    status: DeploymentStatus


class DeploymentRecord(BaseModel):
    id: str
    model_id: str
    model_name: str
    model_version: int
    task: TaskType | None = None
    algorithm: str | None = None
    status: DeploymentStatus
    endpoint: str
    feature_names: list[str] = Field(default_factory=list)
    updated_at: str
    created_at: str | None = None


class PredictRequest(BaseModel):
    model_id: str | None = None
    features: list[float | int | str] | dict[str, float | int | str]


class FeatureDriftItem(BaseModel):
    feature: str
    score: float
    status: Literal["low", "moderate", "high"]
    baseline_mean: float | None = None
    observed_mean: float | None = None


class PredictionResult(BaseModel):
    prediction: str | int | float
    model_id: str
    model_name: str
    model_version: int
    latency_ms: float
    drift_score: float
    drift_status: Literal["low", "moderate", "high"]
    probabilities: dict[str, float] | None = None
    anomaly_score: float | None = None
    feature_drift: list[FeatureDriftItem] = Field(default_factory=list)


class MetricPoint(BaseModel):
    label: str
    requests: int
    latency_ms: float
    errors: int = 0


class PredictionLabel(BaseModel):
    label: str
    count: int


class PredictionLogEntry(BaseModel):
    id: int
    model_id: str
    prediction_value: str
    latency_ms: float
    drift_score: float
    status_code: int
    error_message: str | None = None
    created_at: str


class MonitoringSummary(BaseModel):
    request_count: int
    error_count: int
    error_rate: float
    latency_ms: float
    p50_latency_ms: float = 0.0
    p95_latency_ms: float
    p99_latency_ms: float = 0.0
    drift_score: float
    drift_status: Literal["low", "moderate", "high"]
    prediction_distribution: list[PredictionLabel]
    series: list[MetricPoint]
    feature_drifts: list[FeatureDriftItem] = Field(default_factory=list)
    recent_logs: list[PredictionLogEntry] = Field(default_factory=list)


class SimulateTrafficRequest(BaseModel):
    model_id: str | None = None
    count: int = Field(default=12, ge=1, le=100)
    drift_multiplier: float = Field(default=0.0, ge=0.0, le=5.0)
