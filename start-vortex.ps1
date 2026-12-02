<#
.SYNOPSIS
    Starts the VORTEX local backend (FastAPI + C++20/CUDA solver) and frontend.
.PARAMETER Mode
    Frontend run mode: 'dev' (Vite dev server on port 5173) or 'preview' (local production build on port 4173).
.PARAMETER ApiPort
    Local FastAPI port (default: 8000).
#>
param(
    [ValidateSet('dev', 'preview')]
    [string]$Mode = 'dev',
    [int]$ApiPort = 8000
)

$ErrorActionPreference = 'Stop'
$RepoRoot = $PSScriptRoot
$WebDir = Join-Path $RepoRoot 'web'
$PidFile = Join-Path $RepoRoot '.vortex-pids.json'
$FrontendPort = if ($Mode -eq 'preview') { 4173 } else { 5173 }

function Test-PortInUse {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return ($null -ne $conn)
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " VORTEX Local Offline GPU Presentation Launcher" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Check prerequisites
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python is not installed or not on PATH."
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "Node.js / npm is not installed or not on PATH."
}

# Locate native solver binary
$SolverCandidates = @(
    (Join-Path $RepoRoot 'build-cuda\vortex_solver_runner.exe'),
    (Join-Path $RepoRoot 'build-release\vortex_solver_runner.exe'),
    (Join-Path $RepoRoot 'build\vortex_solver_runner.exe')
)
$SolverBin = $SolverCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $SolverBin) {
    Write-Warning "No compiled vortex_solver_runner.exe found in build-cuda/, build-release/, or build/. Backend will report degraded status."
} else {
    Write-Host "[OK] Native solver binary: $SolverBin" -ForegroundColor Green
}

# Check port conflicts
if (Test-PortInUse -Port $ApiPort) {
    throw "Port $ApiPort is already in use. Run .\stop-vortex.ps1 or free port $ApiPort first."
}
if (Test-PortInUse -Port $FrontendPort) {
    throw "Port $FrontendPort is already in use. Run .\stop-vortex.ps1 or free port $FrontendPort first."
}

# Launch FastAPI backend
Write-Host "[1/3] Starting FastAPI backend on http://127.0.0.1:$ApiPort ..." -ForegroundColor Yellow
$env:VORTEX_SOLVER_BIN = if ($SolverBin) { $SolverBin } else { '' }
$BackendProc = Start-Process -FilePath 'python' `
    -ArgumentList @('-m', 'uvicorn', 'server.main:app', '--host', '127.0.0.1', '--port', "$ApiPort") `
    -WorkingDirectory $RepoRoot `
    -PassThru `
    -WindowStyle Hidden

# Wait for backend health endpoint
$HealthUrl = "http://127.0.0.1:$ApiPort/api/v1/health"
$CapsUrl = "http://127.0.0.1:$ApiPort/api/v1/capabilities"
$BackendReady = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 500
    try {
        $health = Invoke-RestMethod -Uri $HealthUrl -Method Get -TimeoutSec 2
        if ($health.status -eq 'online' -or $health.status -eq 'degraded') {
            $BackendReady = $true
            break
        }
    } catch {
        # Keep waiting
    }
}

if (-not $BackendReady) {
    Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
    throw "FastAPI backend failed to respond on $HealthUrl within 15 seconds."
}

$caps = Invoke-RestMethod -Uri $CapsUrl -Method Get -TimeoutSec 5
$CudaStatus = if ($caps.cuda.available) {
    "CUDA READY ($($caps.cuda.device_name), SM $($caps.cuda.compute_capability))"
} else {
    "CPU HOST ONLY (CUDA unavailable)"
}
Write-Host "[OK] Backend online | $CudaStatus" -ForegroundColor Green

# Launch frontend
if ($Mode -eq 'preview') {
    Write-Host "[2/3] Building production frontend with local API target http://127.0.0.1:$ApiPort ..." -ForegroundColor Yellow
    Push-Location $WebDir
    try {
        $env:VITE_API_BASE_URL = "http://127.0.0.1:$ApiPort"
        & npm run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend production build failed." }
    } finally {
        Pop-Location
    }
    Write-Host "[3/3] Starting Vite preview server on http://127.0.0.1:$FrontendPort ..." -ForegroundColor Yellow
    $FrontendProc = Start-Process -FilePath 'cmd.exe' `
        -ArgumentList @('/c', "npx vite preview --host 127.0.0.1 --port $FrontendPort") `
        -WorkingDirectory $WebDir `
        -PassThru `
        -WindowStyle Hidden
} else {
    Write-Host "[2/3] Starting Vite dev server on http://127.0.0.1:$FrontendPort ..." -ForegroundColor Yellow
    $env:VITE_API_BASE_URL = "http://127.0.0.1:$ApiPort"
    $FrontendProc = Start-Process -FilePath 'cmd.exe' `
        -ArgumentList @('/c', "npm run dev -- --host 127.0.0.1 --port $FrontendPort") `
        -WorkingDirectory $WebDir `
        -PassThru `
        -WindowStyle Hidden
}

# Wait for frontend
$FrontendUrl = "http://127.0.0.1:$FrontendPort/"
$FrontendReady = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 500
    try {
        $resp = Invoke-WebRequest -Uri $FrontendUrl -UseBasicParsing -TimeoutSec 2
        if ($resp.StatusCode -eq 200) {
            $FrontendReady = $true
            break
        }
    } catch {
        # Keep waiting
    }
}

if (-not $FrontendReady) {
    Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
    Stop-Process -Id $FrontendProc.Id -Force -ErrorAction SilentlyContinue
    throw "Frontend server failed to respond on $FrontendUrl within 15 seconds."
}

# Save PIDs for stop-vortex.ps1
@{
    backend_pid = $BackendProc.Id
    frontend_pid = $FrontendProc.Id
    api_port = $ApiPort
    frontend_port = $FrontendPort
    mode = $Mode
} | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host " VORTEX IS READY FOR PRESENTATION" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host " Frontend URL : $FrontendUrl"
Write-Host " Backend API  : http://127.0.0.1:$ApiPort/api/docs"
Write-Host " Compute Mode : $CudaStatus"
Write-Host " Stop Command : .\stop-vortex.ps1"
Write-Host "============================================================" -ForegroundColor Green
