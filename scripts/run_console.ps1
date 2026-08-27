# The risk console: alert queue, case review, detector tuning, live training.
# Warms the encoder, embeddings and probes on startup, then serves on :8500.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\python.exe -m kavach.serve @args
