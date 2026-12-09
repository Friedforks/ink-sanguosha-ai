param(
    [int]$AiPort = 8788,
    [int]$GoPort = 3188,
    [switch]$LocalOnly
)

$ErrorActionPreference = "Stop"
$AiRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$WorkspaceRoot = Split-Path -Parent $AiRoot
$GameRoot = Join-Path $WorkspaceRoot "ink-sanguosha"
$Uvicorn = Join-Path $AiRoot ".venv\Scripts\uvicorn.exe"
$ServeDir = Join-Path $AiRoot "serve"
$Cloudflared = Join-Path $AiRoot "bin\cloudflared.exe"

# 1. Start local ONNX AI server (online learning OFF by default; promote via the offline gate)
if (-not (Get-NetTCPConnection -LocalPort $AiPort -State Listen -ErrorAction SilentlyContinue)) {
    Write-Host "[1/3] Starting ONNX AI server (online learning off, offline-gate promotion) on http://127.0.0.1:$AiPort ..." -ForegroundColor Cyan
    $env:INK_ONLINE_ENABLED = "0"
    $env:INK_ONLINE_DEVICE = "cpu"
    if (-not $env:INK_ADMIN_TOKEN) {
        $bytes = New-Object byte[] 32
        [System.Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
        $env:INK_ADMIN_TOKEN = [BitConverter]::ToString($bytes).Replace("-", "")
        Write-Host "      Generated INK_ADMIN_TOKEN: $env:INK_ADMIN_TOKEN" -ForegroundColor Yellow
    }
    Start-Process -FilePath $Uvicorn -ArgumentList "server:app", "--app-dir", $ServeDir, "--host", "127.0.0.1", "--port", "$AiPort" -WindowStyle Minimized
    for ($i = 0; $i -lt 25; $i++) {
        Start-Sleep -Milliseconds 300
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$AiPort/health" -TimeoutSec 2
            if ($h.status -eq "ok") { Write-Host "      ONNX AI server ready (standard/military8/kingdoms)" -ForegroundColor Green; break }
        } catch {}
    }
} else {
    Write-Host "[1/3] ONNX AI server already listening on 127.0.0.1:$AiPort" -ForegroundColor Green
}

# 2. Start Go backend (WebSocket + full platform + localrl loopback)
if (-not (Get-NetTCPConnection -LocalPort $GoPort -State Listen -ErrorAction SilentlyContinue)) {
    Write-Host "[2/3] Starting Go backend on http://127.0.0.1:$GoPort ..." -ForegroundColor Cyan
    $env:INK_LISTEN = "127.0.0.1:$GoPort"
    $env:INK_DATA_DIR = ".ink-server/live-go"
    $env:INK_GO_BINARY = ".ink-server/platform-preview/ink-server.exe"
    $env:INK_UI_DIR = ".ink-server/platform-preview/ui"
    $env:INK_LOCAL_RL_URL = "http://127.0.0.1:$AiPort/decide"
    Start-Process -FilePath "node" -ArgumentList "backend/start.mjs" -WorkingDirectory $GameRoot -WindowStyle Minimized
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 300
        try {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:$GoPort/api/ready" -TimeoutSec 2
            if ($r.ready) { Write-Host "      Go backend ready at http://127.0.0.1:$GoPort" -ForegroundColor Green; break }
        } catch {}
    }
} else {
    Write-Host "[2/3] Go backend already listening on 127.0.0.1:$GoPort" -ForegroundColor Green
}

if ($LocalOnly) {
    Write-Host "`nAll local services ready! Open http://127.0.0.1:$GoPort in your browser." -ForegroundColor Yellow
    exit 0
}

# 3. Expose Go backend over public Cloudflare HTTPS/WSS tunnel
Write-Host "`n[3/3] Starting public HTTPS/WSS tunnel -> http://127.0.0.1:$GoPort" -ForegroundColor Cyan
Write-Host "      Open the https://... URL below directly in any browser (AI runs locally at ~1ms via localrl!)." -ForegroundColor Yellow
Write-Host "      Keep this window open while playing (Ctrl+C to stop).`n" -ForegroundColor DarkGray
& $Cloudflared tunnel --url "http://127.0.0.1:$GoPort" --metrics 127.0.0.1:0 --no-autoupdate
