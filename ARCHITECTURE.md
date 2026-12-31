# MLOpsHub Architecture

MLOpsHub is a full-stack machine learning lifecycle platform demonstrating:

```
Data → Training → Evaluation → Versioning → Deployment → Monitoring
```

## System Topology

```mermaid
flowchart LR
  UI["TanStack Start / React Dashboard\n(src/routes/* & src/components/pages/*)"]
  Client["Typed HTTP Client\n(src/lib/mlops-api.ts)"]
  API["FastAPI Service\n(ml-service/app/main.py)"]
  Engine["MLOpsEngine\n(scikit-learn + drift)"]
  DB[("SQLite WAL\n(/data/mlopshub.db)")]
  Store[("Disk Storage\n(/data/datasets & /data/artifacts)")]

  UI --> Client
  Client -- "REST JSON / multipart" --> API
  API --> Engine
  Engine --> DB
  Engine --> Store
```

## Architectural Boundaries

1. **Web Dashboard (`src/`)**
   - Built with TanStack Start, TanStack Router, TanStack Query, React 19, Tailwind CSS v4, Radix UI, and Recharts.
   - Communicates exclusively through the typed client in `src/lib/mlops-api.ts`.
   - When the backend is unreachable, read-only preview fixtures from `src/lib/demo-data.ts` are displayed with an explicit offline banner; all mutating actions are disabled so fake operations are never simulated.

2. **Python ML Service (`ml-service/`)**
   - Owns all CSV validation, preprocessing, scikit-learn training, artifact persistence (`.joblib`), inference caching, and drift scoring.
   - Persists durable metadata in SQLite with WAL mode enabled (`PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;`).
   - Uses a bounded in-memory LRU cache (`ModelCache`) so `/predict` serves cached pipelines with low latency.

## SQLite Data Model

- `datasets` — Versioned CSV records (`UNIQUE(name, version)`), SHA-256 checksum, computed `ColumnProfile` statistics, target distribution, and sample rows.
- `models` — Versioned model registry entries (`UNIQUE(model_name, version)`), algorithm, hyperparameters, evaluation metrics, feature importance scores, training baseline statistics, lifecycle status (`staging`, `production`, `archived`), and artifact path.
- `experiments` — Immutable training run records linking model version, dataset version, parameters, metrics, duration (`duration_ms`), and execution status.
- `deployments` — Active and historical serving endpoints (default `/predict`), linked to registered models.
- `prediction_logs` — Every inference event (including validation errors), capturing output, latency (`ms`), per-feature drift score, status code, and timestamp.

## ML Pipeline & Drift Detection

- Every estimator is wrapped in `sklearn.pipeline.Pipeline` with `ColumnTransformer`:
  - Numeric columns: `SimpleImputer(strategy="median")` + `StandardScaler()`.
  - Categorical columns: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.
- Supported tasks & estimators:
  - **Classification:** `RandomForestClassifier`, `LogisticRegression`, `GradientBoostingClassifier` (`accuracy`, `f1_weighted`, `precision_weighted`, `recall_weighted`).
  - **Regression:** `RandomForestRegressor`, `Ridge`, `GradientBoostingRegressor` (`r2`, `rmse`, `mae`).
  - **Anomaly Detection:** `IsolationForest`, `OneClassSVM` (`outlier_rate`, `mean_decision_score`, `std_decision_score`).
- **Drift Scoring:** On every `/predict` call, numeric features are scored by normalized z-shift (`min(1.0, |x - mean| / (4 * std))`) and categorical features by rarity (`1 - training_freq`). Overall drift score is the mean across features (`low` < 0.25, `moderate` 0.25–0.60, `high` >= 0.60).

## Security Model

- File upload validation restricts extensions to `.csv` and enforces `MLOPSHUB_MAX_UPLOAD_MB`.
- Server-generated UUID filenames prevent path traversal attacks.
- Optional `MLOPSHUB_API_KEY` enforces `X-API-Key` on mutating endpoints and `/predict` while keeping `/health` open for orchestrator probes.
- Browser-side API keys are held in memory only (`src/lib/mlops-api.ts`) and never written to `localStorage`.
- Configurable CORS origins via `MLOPSHUB_CORS_ORIGINS`.
