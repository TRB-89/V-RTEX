<#
.SYNOPSIS
    Runs end-to-end verification of VORTEX native CUDA/CPU solvers, backend API, and frontend build/tests.
#>
param(
    [switch]$IncludeBenchmarks
)

$ErrorActionPreference = 'Stop'
$RepoRoot = $PSScriptRoot
$WebDir = Join-Path $RepoRoot 'web'

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " VORTEX Full Verification Suite" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Native CUDA & Solver Hardware Check
$BuildDir = if (Test-Path (Join-Path $RepoRoot 'build-cuda')) { 'build-cuda' } else { 'build' }
$Runner = Join-Path $RepoRoot "$BuildDir\vortex_solver_runner.exe"
if (-not (Test-Path $Runner)) {
    throw "Native solver runner not found at $Runner"
}

Write-Host "`n[1/5] Querying native solver capabilities & GPU device..." -ForegroundColor Yellow
& $Runner --device-info
if ($LASTEXITCODE -ne 0) { throw "Device info check failed." }

# 2. Native CTest Suite
Write-Host "`n[2/5] Running CTest suite in $BuildDir ..." -ForegroundColor Yellow
& ctest --test-dir (Join-Path $RepoRoot $BuildDir) --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest suite failed." }

# 3. Python Pytest Suite
Write-Host "`n[3/5] Running Python pytest suite..." -ForegroundColor Yellow
Push-Location $RepoRoot
try {
    & python -m pytest -v
    if ($LASTEXITCODE -ne 0) { throw "Pytest suite failed." }
} finally {
    Pop-Location
}

# 4. Frontend Unit Tests, Lint, Typecheck & Build
Write-Host "`n[4/5] Running Frontend Vitest, Lint & Production Build..." -ForegroundColor Yellow
Push-Location $WebDir
try {
    & npm test
    if ($LASTEXITCODE -ne 0) { throw "Vitest failed." }
    & npm run lint
    if ($LASTEXITCODE -ne 0) { throw "Oxlint failed." }
    & npm run build
    if ($LASTEXITCODE -ne 0) { throw "Frontend production build failed." }
} finally {
    Pop-Location
}

# 5. Optional Benchmarks
if ($IncludeBenchmarks) {
    Write-Host "`n[5/5] Running Sparse & GPU Benchmarks..." -ForegroundColor Yellow
    $SparseBench = Join-Path $RepoRoot "$BuildDir\vortex_sparse_benchmarks.exe"
    $GpuBench = Join-Path $RepoRoot "$BuildDir\vortex_gpu_benchmarks.exe"
    if (Test-Path $SparseBench) { & $SparseBench }
    if (Test-Path $GpuBench) { & $GpuBench --quick }
} else {
    Write-Host "`n[5/5] Benchmarks skipped (pass -IncludeBenchmarks to run)." -ForegroundColor Gray
}

Write-Host "`n[PASS] All VORTEX verification gates succeeded!" -ForegroundColor Green
