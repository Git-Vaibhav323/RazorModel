# Local Razorpay-shaped gateway. Not used in live test mode.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\python.exe -m uvicorn kavach.ingest.mock_gateway:app --host 127.0.0.1 --port 8001 --reload
