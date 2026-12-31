from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import Settings
from .db import Database
from .ml_engine import MLOpsEngine, ValidationError
from .schemas import (
    ABPredictRequest,
    ABPredictResponse,
    ActivityLogEntry,
    AutoMLRequest,
    AutoMLResult,
    DatasetAnalysis,
    DatasetRecord,
    DeploymentCreate,
    DeploymentRecord,
    DeploymentUpdate,
    ExperimentRecord,
    InsightsSummary,
    ModelRecord,
    ModelStatusUpdate,
    MonitoringSummary,
    PredictionResult,
    PredictRequest,
    RetrainRequest,
    ServiceHealth,
    SimulateTrafficRequest,
    SystemInfo,
    TrainRequest,
)

logger = logging.getLogger("mlopshub")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    engine = MLOpsEngine(cfg, db)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        db.init_schema()
        if cfg.auto_seed:
            engine.seed_defaults_if_empty()
        yield

    app = FastAPI(
        title="MLOpsHub API",
        version="1.0.0",
        description="Model training, experiment tracking, registry, deployment, and monitoring service.",
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.db = db
    app.state.engine = engine

    allow_all = "*" in cfg.cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all else cfg.cors_origins,
        allow_origin_regex=None if allow_all else r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if cfg.api_key and x_api_key != cfg.api_key:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")

    @app.exception_handler(ValidationError)
    async def handle_validation_error(_: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc), "code": "validation_error"})

    @app.exception_handler(LookupError)
    async def handle_lookup_error(_: Request, exc: LookupError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc), "code": "not_found"})

    @app.exception_handler(RuntimeError)
    async def handle_conflict_error(_: Request, exc: RuntimeError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc), "code": "conflict"})

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred.", "code": "internal_error"},
        )

    @app.get("/health", response_model=ServiceHealth, tags=["System"])
    def health() -> ServiceHealth:
        deployments = db.list_deployments()
        active_count = sum(1 for d in deployments if d["status"] == "active")
        return ServiceHealth(
            status="ok",
            datasets=db.count_rows("datasets"),
            models=db.count_rows("models"),
            active_deployments=active_count,
            request_count=db.count_rows("prediction_logs"),
            api_key_required=bool(cfg.api_key),
        )

    @app.get("/datasets", response_model=list[DatasetRecord], tags=["Datasets"])
    def list_datasets() -> list[dict[str, Any]]:
        return db.list_datasets()

    @app.get("/datasets/{dataset_id}", response_model=DatasetRecord, tags=["Datasets"])
    def get_dataset(dataset_id: str) -> dict[str, Any]:
        record = db.get_dataset(dataset_id)
        if not record:
            raise LookupError(f"Dataset '{dataset_id}' not found.")
        return record

    @app.post(
        "/datasets",
        response_model=DatasetRecord,
        status_code=201,
        dependencies=[Depends(require_api_key)],
        tags=["Datasets"],
    )
    async def upload_dataset(
        file: UploadFile = File(...),
        name: str = Form(...),
        task: str = Form(...),
        target_column: str | None = Form(default=None),
    ) -> dict[str, Any]:
        filename = (file.filename or "").lower()
        if not filename.endswith(".csv"):
            raise ValidationError("Only .csv files are supported.")
        raw_bytes = await file.read()
        return engine.ingest_dataset(
            raw_bytes=raw_bytes,
            name=name,
            task=task,
            target_column=target_column,
            source="upload",
        )

    @app.get("/experiments", response_model=list[ExperimentRecord], tags=["Experiments"])
    def list_experiments() -> list[dict[str, Any]]:
        return db.list_experiments()

    @app.post(
        "/train",
        response_model=ModelRecord,
        status_code=201,
        dependencies=[Depends(require_api_key)],
        tags=["Training"],
    )
    def train(payload: TrainRequest) -> dict[str, Any]:
        return engine.train_model(
            dataset_id=payload.dataset_id,
            model_name=payload.model_name,
            task=payload.task,
            algorithm=payload.algorithm,
            hyperparameters=payload.hyperparameters,
            test_size=payload.test_size,
            random_state=payload.random_state,
        )

    @app.get("/models", response_model=list[ModelRecord], tags=["Models"])
    def list_models() -> list[dict[str, Any]]:
        return db.list_models()

    @app.get("/models/{model_id}", response_model=ModelRecord, tags=["Models"])
    def get_model(model_id: str) -> dict[str, Any]:
        record = db.get_model(model_id)
        if not record:
            raise LookupError(f"Model '{model_id}' not found.")
        return record

    @app.patch(
        "/models/{model_id}/status",
        response_model=ModelRecord,
        dependencies=[Depends(require_api_key)],
        tags=["Models"],
    )
    def update_model_status(model_id: str, payload: ModelStatusUpdate) -> dict[str, Any]:
        updated = db.update_model_status(model_id, payload.status)
        if not updated:
            raise LookupError(f"Model '{model_id}' not found.")
        return updated

    @app.get("/deployments", response_model=list[DeploymentRecord], tags=["Deployments"])
    def list_deployments() -> list[dict[str, Any]]:
        return db.list_deployments()

    @app.post(
        "/deployments",
        response_model=DeploymentRecord,
        status_code=201,
        dependencies=[Depends(require_api_key)],
        tags=["Deployments"],
    )
    def deploy_model(payload: DeploymentCreate) -> dict[str, Any]:
        model = db.get_model(payload.model_id)
        if not model:
            raise LookupError(f"Model '{payload.model_id}' not found.")
        endpoint = payload.endpoint.strip()
        if not endpoint.startswith("/"):
            endpoint = f"/{endpoint}"
        return db.upsert_deployment(
            deployment_id=f"dep-{uuid.uuid4().hex[:8]}",
            model_id=model["id"],
            model_name=model["model_name"],
            model_version=model["version"],
            endpoint=endpoint,
        )

    @app.patch(
        "/deployments/{deployment_id}",
        response_model=DeploymentRecord,
        dependencies=[Depends(require_api_key)],
        tags=["Deployments"],
    )
    def update_deployment(deployment_id: str, payload: DeploymentUpdate) -> dict[str, Any]:
        updated = db.update_deployment_status(deployment_id, payload.status)
        if not updated:
            raise LookupError(f"Deployment '{deployment_id}' not found.")
        return updated

    @app.post(
        "/predict",
        response_model=PredictionResult,
        dependencies=[Depends(require_api_key)],
        tags=["Inference"],
    )
    def predict(payload: PredictRequest) -> dict[str, Any]:
        return engine.predict(features=payload.features, model_id=payload.model_id)

    @app.post(
        "/predict/ab",
        response_model=ABPredictResponse,
        dependencies=[Depends(require_api_key)],
        tags=["Inference"],
    )
    def predict_ab(payload: ABPredictRequest) -> dict[str, Any]:
        return engine.predict_ab(
            model_a_id=payload.model_a_id,
            model_b_id=payload.model_b_id,
            features=payload.features,
        )

    @app.post(
        "/predict/{model_id}",
        response_model=PredictionResult,
        dependencies=[Depends(require_api_key)],
        tags=["Inference"],
    )
    def predict_by_model(model_id: str, payload: PredictRequest) -> dict[str, Any]:
        return engine.predict(features=payload.features, model_id=model_id)

    @app.get("/monitoring/summary", response_model=MonitoringSummary, tags=["Monitoring"])
    def monitoring_summary() -> dict[str, Any]:
        return engine.monitoring_summary()

    @app.post(
        "/monitoring/simulate",
        response_model=list[PredictionResult],
        dependencies=[Depends(require_api_key)],
        tags=["Monitoring"],
    )
    def simulate_traffic(payload: SimulateTrafficRequest) -> list[dict[str, Any]]:
        return engine.simulate_traffic(
            model_id=payload.model_id,
            count=payload.count,
            drift_multiplier=payload.drift_multiplier,
        )

    @app.get(
        "/datasets/{dataset_id}/analysis",
        response_model=DatasetAnalysis,
        tags=["Datasets"],
    )
    def analyze_dataset(dataset_id: str) -> dict[str, Any]:
        return engine.analyze_dataset(dataset_id)

    @app.delete(
        "/datasets/{dataset_id}",
        dependencies=[Depends(require_api_key)],
        tags=["Datasets"],
    )
    def delete_dataset(dataset_id: str) -> dict[str, Any]:
        deleted = db.delete_dataset(dataset_id)
        db.log_activity("dataset_deleted", "dataset", dataset_id, {"name": deleted["name"]})
        return {"deleted": True, "id": dataset_id}

    @app.post(
        "/automl",
        response_model=AutoMLResult,
        status_code=201,
        dependencies=[Depends(require_api_key)],
        tags=["Training"],
    )
    def run_automl(payload: AutoMLRequest) -> dict[str, Any]:
        return engine.run_automl(
            dataset_id=payload.dataset_id,
            model_prefix=payload.model_prefix,
            task=payload.task,
            test_size=payload.test_size,
            random_state=payload.random_state,
        )

    @app.delete(
        "/models/{model_id}",
        dependencies=[Depends(require_api_key)],
        tags=["Models"],
    )
    def delete_model(model_id: str) -> dict[str, Any]:
        deleted = db.delete_model(model_id)
        db.log_activity("model_deleted", "model", model_id, {"model_name": deleted["model_name"]})
        return {"deleted": True, "id": model_id}

    @app.post(
        "/deployments/{deployment_id}/rollback",
        response_model=DeploymentRecord,
        dependencies=[Depends(require_api_key)],
        tags=["Deployments"],
    )
    def rollback_deployment(deployment_id: str) -> dict[str, Any]:
        updated = db.update_deployment_status(deployment_id, "active")
        if not updated:
            raise LookupError(f"Deployment '{deployment_id}' not found.")
        db.log_activity(
            "deployment_rollback",
            "deployment",
            deployment_id,
            {"model_id": updated["model_id"], "model_version": updated["model_version"]},
        )
        return updated

    @app.post(
        "/monitoring/retrain-on-drift",
        response_model=ModelRecord,
        status_code=201,
        dependencies=[Depends(require_api_key)],
        tags=["Monitoring"],
    )
    def retrain_on_drift(payload: RetrainRequest) -> dict[str, Any]:
        return engine.retrain_on_drift(model_id=payload.model_id, force=payload.force)

    @app.get("/insights", response_model=InsightsSummary, tags=["Monitoring"])
    def insights() -> dict[str, Any]:
        return engine.insights_summary()

    @app.get("/activity", response_model=list[ActivityLogEntry], tags=["System"])
    def activity() -> list[dict[str, Any]]:
        return db.list_activity_logs(limit=40)

    @app.get("/system/info", response_model=SystemInfo, tags=["System"])
    def system_info() -> dict[str, Any]:
        return engine.system_info()

    @app.post(
        "/system/reset",
        dependencies=[Depends(require_api_key)],
        tags=["System"],
    )
    def reset_workspace(reseed: bool = False) -> dict[str, Any]:
        paths = db.reset_all_data()
        for raw_path in paths["dataset_paths"] + paths["artifact_paths"]:
            try:
                from pathlib import Path

                p = Path(raw_path)
                if p.exists() and p.is_file():
                    p.unlink()
            except OSError:
                logger.warning("Could not remove file during reset: %s", raw_path)
        engine.cache._cache.clear()
        if reseed:
            engine.seed_defaults_if_empty()
            db.log_activity("workspace_reset_reseed", "system", "workspace", {"reseed": True})
        else:
            db.log_activity("workspace_cleared", "system", "workspace", {"reseed": False})
        return {
            "cleared": True,
            "reseeded": reseed,
            "datasets": db.count_rows("datasets"),
            "models": db.count_rows("models"),
        }

    return app


app = create_app()
