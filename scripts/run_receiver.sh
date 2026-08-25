#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec ./.venv/Scripts/python.exe -m uvicorn kavach.ingest.webhook_receiver:app --host 127.0.0.1 --port 8000 --reload
