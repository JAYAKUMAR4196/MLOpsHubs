#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ML_DIR="$ROOT_DIR/ml-service"
VENV_DIR="$ML_DIR/.venv"

echo "==> MLOpsHub Local Launcher (No Docker)"

if [ ! -d "$VENV_DIR" ]; then
  echo "==> Creating Python virtual environment in ml-service/.venv..."
  python3 -m venv "$VENV_DIR"
fi

if ! "$VENV_DIR/bin/python" -c "import fastapi, sklearn, uvicorn" >/dev/null 2>&1; then
  echo "==> Installing Python ML dependencies..."
  "$VENV_DIR/bin/pip" install -r "$ML_DIR/requirements.txt"
fi

if [ ! -d "$ROOT_DIR/node_modules" ]; then
  echo "==> Installing frontend dependencies..."
  (cd "$ROOT_DIR" && npm install)
fi

cleanup() {
  echo ""
  echo "==> Shutting down MLOpsHub local services..."
  if [ -n "${BACKEND_PID:-}" ] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "==> Starting FastAPI ML service on http://localhost:8000 (docs: /docs)..."
(cd "$ML_DIR" && "$VENV_DIR/bin/uvicorn" app.main:app --reload --port 8000) &
BACKEND_PID=$!

sleep 2

echo "==> Starting Pipeline Studio frontend on http://localhost:5173..."
cd "$ROOT_DIR" && npm run dev
