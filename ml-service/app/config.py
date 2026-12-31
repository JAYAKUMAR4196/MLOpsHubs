from __future__ import annotations

import os
from pathlib import Path


def _parse_origins(raw: str) -> list[str]:
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:5173"]


class Settings:
    """Environment-backed service configuration."""

    def __init__(self) -> None:
        base_dir = Path(os.getenv("MLOPSHUB_DATA_DIR", "./data")).resolve()
        self.data_dir: Path = base_dir
        self.db_path: Path = base_dir / "mlopshub.db"
        self.datasets_dir: Path = base_dir / "datasets"
        self.artifacts_dir: Path = base_dir / "artifacts"
        self.cors_origins: list[str] = _parse_origins(
            os.getenv(
                "MLOPSHUB_CORS_ORIGINS",
                "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173",
            )
        )
        self.api_key: str | None = os.getenv("MLOPSHUB_API_KEY", "").strip() or None
        self.max_upload_mb: int = max(1, int(os.getenv("MLOPSHUB_MAX_UPLOAD_MB", "10")))
        self.max_upload_bytes: int = self.max_upload_mb * 1024 * 1024
        self.drift_warn_threshold: float = float(os.getenv("MLOPSHUB_DRIFT_WARN", "0.25"))
        self.drift_high_threshold: float = float(os.getenv("MLOPSHUB_DRIFT_HIGH", "0.60"))
        self.model_cache_size: int = max(1, int(os.getenv("MLOPSHUB_MODEL_CACHE_SIZE", "16")))
        self.auto_seed: bool = os.getenv("MLOPSHUB_AUTO_SEED", "true").lower() in {"1", "true", "yes"}

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
