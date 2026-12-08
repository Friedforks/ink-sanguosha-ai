$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "Starting Ink Sanguosha RL ONNX Server on http://127.0.0.1:8788 ..."
& "$dir\.venv\Scripts\uvicorn.exe" server:app --app-dir "$dir\serve" --host 127.0.0.1 --port 8788
