#!/usr/bin/env bash
# The risk console: alert queue, case review, detector tuning, live training.
# Warms the encoder, embeddings and probes on startup, then serves on :8500.
set -euo pipefail
cd "$(dirname "$0")/.."
./.venv/Scripts/python.exe -m kavach.serve "$@"
