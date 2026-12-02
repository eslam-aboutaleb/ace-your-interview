#!/usr/bin/env bash
# Start the real FastAPI backend for the Playwright suite against a fresh,
# seeded SQLite database. PYTHON points at an interpreter with the backend
# installed (CI installs it with pip; locally use backend/.venv).
set -euo pipefail
cd "$(dirname "$0")/../.."

export STUDY_LEARNING_DB_PATH="${E2E_DB_PATH:-/tmp/ayi-e2e-learning.db}"
export STUDY_ENABLE_JOURNEYS_V1=true
# Local E2E only: the dev-auth bypass never verifies real sessions, but
# the backend refuses to boot without a strong secret configured.
export STUDY_AUTH_SECRET_KEY="${E2E_AUTH_SECRET_KEY:-e2e-local-secret-key-0123456789abcdef0123456789abcdef}"
# Localhost dev-auth bypass: the E2E browser session authenticates as
# "local-dev", the same identity the seed script writes rows for.
export STUDY_DEV_AUTH_BYPASS_LOCALHOST=true
export STUDY_ALLOW_INSECURE_DEV_ENCRYPTION_FALLBACK=true
export STUDY_INSECURE_DEV_CREDENTIALS_ENCRYPTION_SECRET="${E2E_CREDENTIALS_SECRET:-e2e-credentials-secret-0123456789abcdef0123456789abcdef}"
PYTHON_BIN="${PYTHON:-python}"

rm -f "$STUDY_LEARNING_DB_PATH"
"$PYTHON_BIN" backend/scripts/seed_e2e_journey.py --out frontend/e2e/seed.json
exec "$PYTHON_BIN" -m uvicorn app.main:app --app-dir backend --port 8001
