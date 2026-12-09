param(
    [int]$Port = 8788,
    [ValidateSet("cloudflare", "ssh")]
    [string]$Tunnel = "cloudflare"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Uvicorn = Join-Path $Root ".venv\Scripts\uvicorn.exe"
$ServeDir = Join-Path $Root "serve"
$Cloudflared = Join-Path $Root "bin\cloudflared.exe"

# 1. Start local ONNX OpenAI-compatible server if not already listening
$listening = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if (-not $listening) {
    Write-Host "[1/2] Starting local ONNX inference server on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
    # Online learning is OFF by default; management endpoints need this token.
    $env:INK_ONLINE_ENABLED = "0"
    if (-not $env:INK_ADMIN_TOKEN) {
        $bytes = New-Object byte[] 32
        [System.Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
        $env:INK_ADMIN_TOKEN = [BitConverter]::ToString($bytes).Replace("-", "")
        Write-Host "      Generated INK_ADMIN_TOKEN: $env:INK_ADMIN_TOKEN" -ForegroundColor Yellow
    }
    Start-Process -FilePath $Uvicorn -ArgumentList "server:app", "--app-dir", $ServeDir, "--host", "127.0.0.1", "--port", "$Port" -WindowStyle Minimized
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Milliseconds 300
        try {
            $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
            if ($resp.status -eq "ok") {
                Write-Host "      ONNX server ready ($($resp.model_path))" -ForegroundColor Green
                break
            }
        } catch {}
    }
} else {
    Write-Host "[1/2] ONNX inference server already listening on 127.0.0.1:$Port" -ForegroundColor Green
}

# 2. Expose over public HTTPS tunnel for the cloud-deployed Sanguosha site
Write-Host ""
Write-Host "[2/2] Starting public HTTPS tunnel -> http://127.0.0.1:$Port" -ForegroundColor Cyan
Write-Host "      When the https://... URL appears below, paste '<URL>/v1' into:" -ForegroundColor Yellow
Write-Host "      [接入模型] -> 模型平台: 自定义兼容服务 -> API 地址" -ForegroundColor Yellow
Write-Host "      API Key: ink-rl  |  模型 ID: ink-rl-v2  |  调用上限: 2000" -ForegroundColor Yellow
Write-Host "      Keep this window open while playing (Ctrl+C to stop)." -ForegroundColor DarkGray
Write-Host ""

if ($Tunnel -eq "cloudflare" -and (Test-Path $Cloudflared)) {
    & $Cloudflared tunnel --url "http://127.0.0.1:$Port" --no-autoupdate
} else {
    ssh -T -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -R "80:127.0.0.1:$Port" nokey@localhost.run
}
