#!/usr/bin/env bash
# One-shot pipeline: raw signal -> frozen encoder -> probes -> report.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe

echo -e "\n=== 1/5  capture webhook stream ==="
$PY -m kavach.ingest.capture --fresh "$@"
echo -e "\n=== 2/5  featurise (point-in-time) ==="
$PY -m kavach.data.featurize
echo -e "\n=== 3/5  masked-feature pretraining ==="
$PY -m kavach.model.pretrain
echo -e "\n=== 4/5  train probes on the frozen encoder ==="
$PY -m kavach.probes.train_all
echo -e "\n=== 5/5  ablation: does the encoder earn its place? ==="
$PY -m kavach.eval.ablation

echo -e "\nDone. Open the console with:  make console"
