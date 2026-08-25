# One-shot pipeline: raw signal -> frozen encoder -> probes -> report.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"

Write-Host "`n=== 1/4  capture webhook stream ===" -ForegroundColor Cyan
& $py -m kavach.ingest.capture --fresh @args

Write-Host "`n=== 2/4  featurise (point-in-time) ===" -ForegroundColor Cyan
& $py -m kavach.data.featurize

Write-Host "`n=== 3/4  masked-feature pretraining ===" -ForegroundColor Cyan
& $py -m kavach.model.pretrain

Write-Host "`n=== 4/4  train probes on the frozen encoder ===" -ForegroundColor Cyan
& $py -m kavach.probes.train_all

Write-Host "`nDone. Launch the demo with:  make demo" -ForegroundColor Green
