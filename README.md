# MLOpsHub — Model Training & Deployment Platform

MLOpsHub is a full-stack machine learning lifecycle platform demonstrating:

`Data → Training → Evaluation → Versioning → Deployment → Monitoring`

## Features

- **Datasets (`/datasets`):** CSV upload, validation, automatic versioning (`v1`, `v2`, …), summary statistics, target distribution chart, and sample rows preview.
- **Experiments (`/experiments`):** Real scikit-learn training for **classification**, **regression**, and **anomaly detection**, plus run comparison charts and tracked metrics/parameters/runtime.
- **Models (`/models`):** Versioned model registry with lifecycle status (`staging`, `production`, `archived`), evaluation metrics, feature importances, and one-click deploy.
- **Deployments (`/deployments`):** Active/inactive serving endpoint management (`POST /predict`) and a dynamic live prediction tester generated from each model's feature schema.
- **Monitoring (`/monitoring`):** Request count, latency (mean & p95), error rate, prediction distribution, per-feature data drift indicators, recent inference logs, and live traffic/drift simulation.
- **API Reference (`/api`):** Full endpoint reference, interactive JSON tester, and copyable `curl` / Python snippets.
- **Settings (`/settings`):** Configure ML service base URL, optional in-memory `X-API-Key`, drift warning threshold, and live `/health` diagnostics.

On first startup with an empty database, the FastAPI service automatically seeds:
1. `iris-species` (classification), `diabetes-progression` (regression), and `sensor-anomalies` (anomaly detection) datasets.
2. A pre-trained, actively deployed `iris-species-classifier` (`v1`) model with baseline monitoring logs so the platform works immediately.

## Quick Start — Option A: Without Docker (One Command)

Requires Python 3.11+ and Node.js 20+. Starts both the FastAPI + scikit-learn ML service and the Pipeline Studio frontend locally (creates `ml-service/.venv` automatically if missing):

```bash
npm run dev:local
```

- Pipeline Studio: `http://localhost:5173`
- FastAPI ML service: `http://localhost:8000`
- OpenAPI / Swagger docs: `http://localhost:8000/docs`

Press `Ctrl+C` to stop both services cleanly.

## Quick Start — Option B: With Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

- Web dashboard: `http://localhost:5173`
- FastAPI ML service: `http://localhost:8000`
- OpenAPI / Swagger docs: `http://localhost:8000/docs`

## Local Development (without Docker)

### 1. Start the Python FastAPI ML Service

```bash
cd ml-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2. Start the Frontend Dashboard

```bash
npm install
npm run dev
```

Visit `http://localhost:5173` (or the port printed by Vite).

## Running Tests

### Backend (`pytest`)
```bash
cd ml-service
pytest -v
```

### Frontend (`vitest`)
```bash
npm test
```

### Frontend Type-check & Production Build
```bash
npx tsc --noEmit
npm run build
```

## Environment Variables

See `.env.example` for all supported options:

| Variable | Default | Purpose |
| --- | --- | --- |
| `VITE_MLOPS_API_URL` | `http://localhost:8000` | Base URL used by the frontend HTTP client |
| `MLOPSHUB_DATA_DIR` | `./data` | Directory holding `mlopshub.db`, uploaded CSVs, and `.joblib` artifacts |
| `MLOPSHUB_CORS_ORIGINS` | `http://localhost:5173,...` | Comma-separated allowed CORS origins |
| `MLOPSHUB_API_KEY` | *(empty)* | Optional API key required as `X-API-Key` on mutating & `/predict` routes |
| `MLOPSHUB_MAX_UPLOAD_MB` | `10` | Maximum CSV upload size |
| `MLOPSHUB_DRIFT_WARN` | `0.25` | Moderate drift threshold |
| `MLOPSHUB_DRIFT_HIGH` | `0.60` | High drift threshold |
| `MLOPSHUB_AUTO_SEED` | `true` | Seed example datasets and baseline Iris model when DB is empty |

## Example Prediction Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

## Architecture

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the system diagram, SQLite schema, ML pipeline design, drift algorithm, and security model.
