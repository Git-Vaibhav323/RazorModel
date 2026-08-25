# Webhook receiver. Also the process you expose via ngrok in live test mode.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\python.exe -m uvicorn kavach.ingest.webhook_receiver:app --host 127.0.0.1 --port 8000 --reload
