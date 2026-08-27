# One-shot pipeline: raw signal -> frozen encoder -> probes -> report.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"

Write-Host "`n=== 1/5  capture webhook stream ===" -ForegroundColor Cyan
& $py -m kavach.ingest.capture --fresh @args

Write-Host "`n=== 2/5  featurise (point-in-time) ===" -ForegroundColor Cyan
& $py -m kavach.data.featurize

Write-Host "`n=== 3/5  masked-feature pretraining ===" -ForegroundColor Cyan
& $py -m kavach.model.pretrain

Write-Host "`n=== 4/5  train probes on the frozen encoder ===" -ForegroundColor Cyan
& $py -m kavach.probes.train_all

Write-Host "`n=== 5/5  ablation: does the encoder earn its place? ===" -ForegroundColor Cyan
& $py -m kavach.eval.ablation

Write-Host "`nDone. Open the console with:  make console" -ForegroundColor Green
