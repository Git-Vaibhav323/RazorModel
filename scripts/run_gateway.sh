#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec ./.venv/Scripts/python.exe -m uvicorn kavach.ingest.mock_gateway:app --host 127.0.0.1 --port 8001 --reload
