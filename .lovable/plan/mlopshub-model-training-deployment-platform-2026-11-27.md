# MLOpsHub — Model Training & Deployment Platform

## Overview
A full-stack machine-learning operations platform implementing the complete ML lifecycle:

`Data → Training → Evaluation → Versioning → Deployment → Monitoring`

Built as a **Crisp Light Mode Pipeline Studio** with a top-navigation shell (sidebar removed), an interactive 6-stage workflow canvas on `/`, a step-by-step Quickstart Guide, and a replayable 8-step **App Tour**.

## Delivered Features

### Frontend (TanStack Start + React 19 + TypeScript + Tailwind CSS v4 + Recharts)
- **Pipeline Studio (`/`)** — Interactive 6-stage workflow canvas (`01 Data → 02 Train → 03 Evaluate → 04 Register → 05 Deploy → 06 Monitor`) with inline **Run AutoML**, **Deploy to `/predict`**, and live **Predict** actions, plus the **How to use MLOpsHub** 6-step guide and copyable Docker/`curl` snippets.
- **Datasets (`/datasets`)** — CSV upload with validation, incremental versioning (`v1`, `v2`, …), column profiling, target distribution chart, and up to 100-row previews.
- **Experiments (`/experiments`)** — Real scikit-learn training launcher across 3 problem types (classification, regression, anomaly detection), one-click **AutoML** sweep with ranked leaderboard, task filtering, and run score comparison chart.
- **Models (`/models`)** — Versioned model registry with lifecycle actions (`staging`, `production`, `archived`), evaluation metrics, feature importance bars, input schemas, and one-click deploy.
- **Deployments (`/deployments`)** — Endpoint management (`/predict`), activate/deactivate controls, version promotion/rollback, and dynamic live Prediction Tester pre-filled from training baselines.
- **Monitoring (`/monitoring`)** — Request volume and latency trends, P50/P95/P99 latency metrics, error rates, prediction distribution, per-feature drift bars, recent inference logs, deterministic analytics insights banner, traffic/drift simulation, and **Retrain on drift**.
- **API Reference (`/api`)** — Full endpoint catalog, interactive JSON `POST /predict` tester, and copyable `curl` / Python snippets.
- **Settings (`/settings`)** — Configurable ML service base URL (`localStorage`), optional in-memory `X-API-Key` header, drift warning threshold, live `/health` diagnostics, runtime CPU/GPU/SQLite system info, and recent activity log.
- **Guided App Tour (`src/components/app-tour.tsx`)** — Replayable 8-step tour that navigates across all routes, supports keyboard controls (`ArrowLeft`, `ArrowRight`, `Escape`), auto-starts once on first visit, and launches from either the top bar or the Quickstart Guide.
- **Branding** — Custom cobalt-blue SVG favicon (`public/favicon.svg`) and MLOpsHub meta tags in `src/routes/__root.tsx` (no Lovable branding/symbol in the UI).

### Backend (`ml-service/` — Python 3.12 + FastAPI + scikit-learn + SQLite WAL)
- **Algorithms**
  - Classification: `RandomForestClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, `SVC`, `GradientBoostingClassifier`
  - Regression: `RandomForestRegressor`, `LinearRegression`, `DecisionTreeRegressor`, `Ridge`, `GradientBoostingRegressor`
  - Anomaly detection: `IsolationForest`, `LocalOutlierFactor` (`novelty=True`), `OneClassSVM`
- **Endpoints**: `/health`, `/datasets`, `/datasets/{id}`, `/datasets/{id}/analysis`, `/experiments`, `/train`, `/automl`, `/models`, `/models/{id}`, `/models/{id}/status`, `/deployments`, `/deployments/{id}`, `/deployments/{id}/rollback`, `/predict`, `/predict/ab`, `/predict/{model_id}`, `/monitoring/summary`, `/monitoring/simulate`, `/monitoring/retrain-on-drift`, `/insights`, `/activity`, `/system/info`.
- **Persistence & Seeding**: SQLite (WAL mode) storing `datasets`, `models`, `experiments`, `deployments`, `prediction_logs`, and `activity_logs` alongside `.csv` and `.joblib` artifacts under `MLOPSHUB_DATA_DIR`. On empty startup, seeds `iris-species`, `diabetes-progression`, `sensor-anomalies`, and an actively deployed `iris-species-classifier v1`.
- **Security**: Upload size/extension validation, UUID filenames, optional `X-API-Key` header protection on mutating/`/predict` routes, configurable CORS (`MLOPSHUB_CORS_ORIGINS`), and `409 Conflict` guards preventing deletion of referenced datasets or active models.

### Infrastructure & Documentation
- `docker-compose.yml` (with persistent `mlopshub_data` volume and `MLOPSHUB_CORS_ORIGINS: "*"`)
- `Dockerfile` (frontend) and `ml-service/Dockerfile` (backend)
- `.env.example`, `README.md`, `ARCHITECTURE.md`, and `roadmap.md`

## Technical Decisions
- Keep the web dashboard in TanStack Start routes communicating solely through the typed HTTP client (`src/lib/mlops-api.ts`).
- Keep scikit-learn execution, artifact storage, and durable ML records in the Python FastAPI service (`ml-service/`) rather than in the edge runtime.
- Keep `src/lib/demo-data.ts` strictly as a read-only preview fallback when the FastAPI service is offline (mutating actions remain disabled offline).
- Keep the API key in browser memory only (never stored in `localStorage`).

## Verification Checklist
- [x] Frontend TypeScript check (`npx tsc --noEmit`) — 0 errors
- [x] Frontend ESLint (`npm run lint`) — 0 errors
- [x] Frontend tests (`npm test` / Vitest) — 3 test files, 13/13 tests passing
- [x] Frontend production build (`npm run build`) — client + SSR + Nitro build cleanly
- [x] Backend tests (`cd ml-service && .venv/bin/python -m pytest -v`) — 5/5 tests passing
- [x] Docker Compose build & smoke check (`GET /health`, `GET /system/info`, `GET /insights`, `POST /predict`, `http://localhost:5173`) — verified when Docker Desktop is running
