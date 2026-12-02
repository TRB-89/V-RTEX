<#
.SYNOPSIS
    Stops any running VORTEX local backend and frontend processes cleanly.
#>
param(
    [int[]]$Ports = @(8000, 5173, 4173)
)

$ErrorActionPreference = 'SilentlyContinue'
$RepoRoot = $PSScriptRoot
$PidFile = Join-Path $RepoRoot '.vortex-pids.json'

Write-Host "Stopping VORTEX local services..." -ForegroundColor Yellow

if (Test-Path $PidFile) {
    $info = Get-Content $PidFile -Raw | ConvertFrom-Json
    foreach ($pidProp in @($info.backend_pid, $info.frontend_pid)) {
        if ($pidProp) {
            Stop-Process -Id $pidProp -Force -ErrorAction SilentlyContinue
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

foreach ($port in $Ports) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        if ($c.OwningProcess -gt 0) {
            Write-Host "Stopping process $($c.OwningProcess) on port $port" -ForegroundColor Gray
            Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Host "[OK] VORTEX local services stopped." -ForegroundColor Green
