#!/usr/bin/env bash
# One-shot pipeline: raw signal -> frozen encoder -> probes -> report.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe

echo -e "\n=== 1/4  capture webhook stream ==="
$PY -m kavach.ingest.capture --fresh "$@"
echo -e "\n=== 2/4  featurise (point-in-time) ==="
$PY -m kavach.data.featurize
echo -e "\n=== 3/4  masked-feature pretraining ==="
$PY -m kavach.model.pretrain
echo -e "\n=== 4/4  train probes on the frozen encoder ==="
$PY -m kavach.probes.train_all
echo -e "\nDone. Launch the demo with:  make demo"
