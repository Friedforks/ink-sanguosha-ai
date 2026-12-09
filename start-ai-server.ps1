$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Online learning is OFF by default; promote checkpoints via the offline gate.
$env:INK_ONLINE_ENABLED = "0"
if (-not $env:INK_ADMIN_TOKEN) {
    $bytes = New-Object byte[] 32
    [System.Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
    $env:INK_ADMIN_TOKEN = [BitConverter]::ToString($bytes).Replace("-", "")
    Write-Host "Generated INK_ADMIN_TOKEN: $env:INK_ADMIN_TOKEN" -ForegroundColor Yellow
}

Write-Host "Starting Ink Sanguosha RL ONNX Server on http://127.0.0.1:8788 ..."
& "$dir\.venv\Scripts\uvicorn.exe" server:app --app-dir "$dir\serve" --host 127.0.0.1 --port 8788
