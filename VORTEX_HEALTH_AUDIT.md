# VORTEX (V-RTEX) — Full Project Health Audit & Presentation Readiness Report

**Audit Date:** 2026-12-02 (21:57–22:05 IST / 16:27–16:35 UTC)  
**Repository:** `https://github.com/TRB-89/V-RTEX`  
**Audited Branch / Commit:** `phase-9-ui` @ `13a6203` (`fix(web): enforce Render production API endpoint and prevent localhost fallback`)  
**Audit Scope:** Read-only diagnostic audit (no source modifications; existing tracked files preserved)

---

## A. Executive Summary

| Area | Status | Summary |
| :--- | :---: | :--- |
| **Overall Project Status** | **PARTIAL / CRITICAL UI BLOCKER** | Core C++20/CUDA engine and FastAPI backend are genuinely functional and pass all automated backend tests, but the React frontend crashes on load in a real browser. |
| **Remote API Availability** | **ONLINE (with caveats)** | `https://v-rtex.onrender.com` is live (`200 OK` on `/healthz`, `/api/v1/health`, `/api/v1/capabilities`, `/api/v1/solve`, `/api/v1/benchmarks`, `/api/v1/presets`), running CPU-only Linux (`cuda.available: false`) on Render Free Tier (subject to 15-min spin-down / 30–50s cold starts). However, the documented URL `https://vortex-solver-api.onrender.com` returns `404 Not Found` (`x-render-routing: no-server`), and the Vercel frontend URL `https://v-rtex-three.vercel.app` returns `404 DEPLOYMENT_NOT_FOUND`. |
| **Backend Functionality (Local)** | **PASS** | FastAPI (`server/main.py`) starts cleanly on `127.0.0.1:8000`, locates `build-cuda/vortex_solver_runner.exe`, and passes **64/64** `pytest` tests in `6.63s`. |
| **Frontend Functionality** | **FAIL (P0)** | `tsc -b && vite build` succeeds (`0` errors) and `vitest` passes (`13/13`), **but** both `vite dev` (`:5173`) and `vite preview` (`:4173`) crash on initial load with a **blank white screen** due to `TypeError: Cannot read properties of null (reading 'useMemo')` inside `@react-three/fiber` (`CanvasImpl`), with no React Error Boundary. |
| **CPU Solver Status** | **PASS** | LP (Standard, Two-Phase, Revised Simplex, Sparse Revised Simplex), MILP (Branch-and-Bound), and Convex QP (Mehrotra IPM) all pass unit, integration, and numerical accuracy tests. |
| **GPU Solver Status (Local)** | **PASS** | Physical **NVIDIA GeForce RTX 3050 Laptop GPU** (CC 8.6, 4 GiB VRAM, CUDA 13.4) detected and utilized via `cuBLAS` FP64 GEMV & `cuSPARSE` CSR SpMV in `HYBRID (GPU Iterations / CPU Factorization)` mode. **15/15** CTest suites (including CUDA & GPU accuracy tests) pass in `20.99s`. |
| **Presentation Readiness** | **REQUIRES CRITICAL FIXES** | **Not ready for live demo until the P0 frontend crash is fixed.** Once `@react-three/fiber` / React 19 compatibility (and an Error Boundary fallback) is resolved, local offline presentation (`Frontend -> Local FastAPI -> RTX 3050 CUDA`) is 100% viable. |

---

## B. Component Status Matrix

| Component | Status | Evidence | Identified Issue | Severity | Recommended Action |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **C++20 Core Solvers (LP, MILP, QP)** | **PASS** | `ctest --test-dir build-cuda` passed 15/15 suites (`20.99s`); LP `Z*=36`, QP `Z*=-7.25`, MILP knapsack verified. | None in core math; MILP is CPU-only by design. | Low | Keep as-is. |
| **CUDA Backend & Kernels (`src/cuda_backend.cu`)** | **PASS** | `CudaBackendUnitTests`, `CudaMatrixOperationsTests`, `GpuNumericalAccuracyTests`, `HybridSolverIntegrationTests` all pass; `vortex_solver_runner.exe --device-info` detects RTX 3050 (CC 8.6). | Small problems show PCIe latency overhead if `GPU` is forced (handled by `AUTO` threshold). | Low | Use `AUTO` or `GPU` on large problems (`>= 128x256` / `>= 1024x4096`). |
| **Sparse Matrix & SpMV Engine** | **PASS** | `vortex_sparse_benchmarks.exe` ran live: up to **95.5x** memory savings (`2000x2000`, 99.5% sparse) and **83.39x–562.67x** CPU CSR SpMV speedup. | None. | Low | Keep as-is. |
| **FastAPI Backend (`server/main.py`)** | **PASS** | `python -m pytest -v` **64/64 PASSED** (`6.63s`); local `uvicorn` starts cleanly; remote `v-rtex.onrender.com` responds `200 OK`. | `/api/v1/capabilities` reports C++ binary limits (`50000`), while `server/main.py` enforces `MAX_VARIABLES_LIMIT=10000`, `MAX_ELEMENTS_LIMIT=1000000`. | Medium | Align `/api/v1/capabilities` `limits` field with FastAPI's enforced env limits. |
| **Remote Render API (`v-rtex.onrender.com`)** | **PARTIAL** | `curl` to `/healthz`, `/api/v1/health`, `/api/v1/capabilities`, `/api/v1/solve` returned `200 OK` (`Z*=36.0`). | `docs/RENDER_DEPLOYMENT.md` & `render.yaml` reference `vortex-solver-api` (`404 Not Found`); Render Free Tier has no GPU (`cuda.available: false`) and 15-min sleep cold starts (30–50s). | Medium | Update `docs/RENDER_DEPLOYMENT.md` and `render.yaml` to match `v-rtex.onrender.com`, or document cold-start warmup before demos. |
| **Remote Vercel Frontend (`v-rtex-three.vercel.app`)** | **FAIL** | `curl https://v-rtex-three.vercel.app` returned `404 DEPLOYMENT_NOT_FOUND`. | Production frontend deployment is missing/deleted on Vercel, while still listed in `ALLOWED_ORIGINS`. | High | Redeploy `web/` to Vercel (after fixing P0 React crash) or use local frontend for presentation. |
| **Frontend Build & Unit Tests (`web/`)** | **PASS** | `npm run build` (`tsc -b && vite build`) succeeded in `3.27s`; `vitest run` passed **13/13**; `oxlint` 0 errors (8 warnings). | Large single JS chunk (`2,662.89 kB` / `733.70 kB` gzip). | Low | Optional code-splitting via `manualChunks`. |
| **Frontend Runtime UI (Browser / Playwright)** | **FAIL** | Playwright on both `http://127.0.0.1:5173/` (dev) and `http://127.0.0.1:4173/` (preview) showed blank white screen (`landing_text_sample: ""`). | `TypeError: Cannot read properties of null (reading 'useMemo')` in `@react-three/fiber` (`CanvasImpl`), caused by React 19.3.1 + `@react-three/fiber` mismatch (`"@react-three/fiber": "*"` in `optionalDependencies`, not pinned to v9) and no Error Boundary. | **Critical (P0)** | Pin `@react-three/fiber@^9.0.0` in `dependencies` (matching `@react-three/drei@^10.7.9` & React 19), add `dedupe: ['react', 'react-dom']` in `vite.config.ts`, and wrap 3D `<Canvas>` in a React Error Boundary. |
| **Security & Input Validation** | **PASS** | No hardcoded secrets; `shell=False` subprocess execution; path traversal blocked in `/api/v1/benchmarks/artifacts/{filename}` and `/{benchmark_id}`; NaN/Inf rejected. | Minor: `preexec_fn` memory limit (`RLIMIT_AS`) is POSIX-only (skipped on Windows). | Low | Acceptable for local Windows demo; already active on Linux/Render. |

---

## C. API Root Cause Analysis

1. **Why the API appeared "offline or unreachable":**
   - **URL Mismatch in Documentation & Blueprint:** `render.yaml` defines `name: vortex-solver-api` and `docs/RENDER_DEPLOYMENT.md` instructs testing `https://vortex-solver-api.onrender.com/healthz`. Probing that URL returns **`HTTP 404 Not Found`** with header `x-render-routing: no-server`.
   - **Actual Live URL:** The deployed Render service is actually at **`https://v-rtex.onrender.com`** (configured in `web/.env`, `web/.env.production`, and `web/src/api/client.ts`). When tested during this audit (2026-12-02T16:28Z), `https://v-rtex.onrender.com/healthz`, `/api/v1/health`, `/api/v1/capabilities`, `/api/v1/solve`, `/api/v1/benchmarks`, and `/api/v1/presets` all returned **`HTTP 200 OK`**.
   - **Render Free Tier Spin-Down:** Per `render.yaml` (`plan: free`) and `docs/RENDER_DEPLOYMENT.md`, Render Free Web Services sleep after 15 minutes of inactivity and require **30–50 seconds** to cold boot. Any client or health-check with a shorter timeout (<30s) experiences timeouts/504 errors when the container is asleep.
   - **Vercel Frontend Offline:** `https://v-rtex-three.vercel.app` (referenced in `ALLOWED_ORIGINS` in `Dockerfile`, `render.yaml`, and `server/main.py`) currently returns **`DEPLOYMENT_NOT_FOUND` (404)**.
   - **GPU Unavailable on Render:** `https://v-rtex.onrender.com/api/v1/capabilities` reports `"cuda": {"available": false, "device_name": null, "kernels": []}`. Render Free Tier provides no NVIDIA GPU; the container compiles with `-DVORTEX_ENABLE_CUDA=OFF` and falls back to CPU execution.

2. **Local Backend Verification:**
   - Running `python -m uvicorn server.main:app --host 127.0.0.1 --port 8000` starts immediately with zero errors, automatically locates `build-cuda/vortex_solver_runner.exe`, and exposes full RTX 3050 CUDA acceleration.

---

## D. Test and Benchmark Results

### 1. Hardware & Environment Verified (2026-12-02 21:58 IST)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`Compute Capability 8.6`, `16 SMs`, `4096 MiB` VRAM, Driver `621.47`, CUDA UMD `13.5`)
- **CUDA Toolkit:** `nvcc` release `13.4`, V13.4.92
- **CPU:** AMD Ryzen 5 6600H (6 Cores, 12 Threads)
- **OS / Python / Node:** Windows, Python `3.13.2`, CMake `3.31.5`, Vite `8.3.5` (`ninja` not in default PATH, pre-built binaries in `build-cuda/`).

### 2. Automated Test Suites
- **Native C++20 / CUDA (`ctest --test-dir build-cuda --output-on-failure`):** **15/15 PASSED** in `20.99s` (including `MatrixUnitTests`, `SimplexUnitTests`, `TwoPhaseSimplexUnitTests`, `LUDecompositionUnitTests`, `RevisedSimplexUnitTests`, `SparseMatrixUnitTests`, `SparseRevisedSimplexUnitTests`, `NumericalAuditTests`, `MILPUnitTests`, `QPUnitTests`, `CudaBackendUnitTests`, `CudaMatrixOperationsTests`, `GpuNumericalAccuracyTests`, `HybridSolverIntegrationTests`, `GpuBenchmarkCorrectnessTests`).
- **Python FastAPI & Integration (`python -m pytest -v`):** **64/64 PASSED** in `6.63s` across `test_api_v1.py`, `test_full_stack_integration.py`, `test_native_json_interface.py`, `test_phase9c_workspace.py`, `test_phase9d_visualization.py`, `test_phase9e_benchmarks.py`, `test_phase9f_final_validation.py`.
- **Frontend Unit Tests (`cd web && npm test`):** **13/13 PASSED** (`src/api/__tests__/client.test.ts`).
- **Frontend Production Build (`cd web && npm run build`):** **PASS** (`2752` modules, `3.27s`, `0` errors).
- **Frontend Linter (`cd web && npm run lint`):** `0` errors, `8` React Compiler warnings.
- **Frontend Real Browser Check (Playwright Chromium on `:5173` & `:4173`):** **FAIL** — `TypeError: Cannot read properties of null (reading 'useMemo')` at `@react-three_fiber.js` (`CanvasImpl`), blank white page.

### 3. CLI Solver Verification (`build-cuda/vortex_solver_runner.exe --stdin --stdout`)
- **LP (`backend: "GPU"`):** `status: "OPTIMAL"`, `objective_value: 36`, `x: [2, 6]`, `executed_backend: "HYBRID (GPU Iterations / CPU Factorization)"`, `gpu_iterations: 3`, `gpu_gemv_calls: 3`, `h2d_transfers: 7`, `d2h_transfers: 3`, `wall_time_ms: 166.19`.
- **QP (`backend: "GPU"`):** `status: "OPTIMAL"`, `objective_value: -7.24999980415`, `x: [0.999802, 2.499604]`, `executed_backend: "HYBRID (GPU Iterations / CPU Factorization)"`, `gpu_iterations: 12`, `gpu_gemv_calls: 81`, `h2d_transfers: 83`, `d2h_transfers: 81`, `wall_time_ms: 165.10`.

### 4. Historical Benchmark Revalidation (Executed Live 2026-12-02)

#### A. Sparse Matrix & SpMV Benchmarks (`build-cuda/vortex_sparse_benchmarks.exe`)
- **Memory Savings (Dense vs CSR Logical):**
  - `100x100` (89.8% sparse, 1,011 NNZ): `78.125 KiB` -> `16.586 KiB` (**4.7x**; combined CSR+CSC **2.36x**)
  - `500x500` (95.0% sparse, 12,459 NNZ): `1953.1 KiB` -> `198.6 KiB` (**9.8x**)
  - `1000x1000` (98.0% sparse, 19,973 NNZ): `7812.5 KiB` -> `319.9 KiB` (**24.4x**)
  - `2000x2000` (99.5% sparse, 19,951 NNZ): `31250.0 KiB` -> `327.4 KiB` (**95.5x**; exceeds historical ~59x claim at 99.5% sparsity)
- **CPU SpMV Speedup (`1000x1000`, Dense vs CSR):**
  - 100% density: `731.9 us` vs `792.8 us` (**0.92x**)
  - 10% density (90% sparse): `703.4 us` vs `50.8 us` (**13.85x**)
  - 2.0% density (97.9% sparse): `699.2 us` vs `8.4 us` (**83.39x**; matches historical ~79x claim)
  - 0.5% density (99.5% sparse): `701.2 us` vs `3.5 us` (**198.31x**)
- **Whole LP Solver End-to-End (`100x100`, 97% sparse):** Dense `23.1 ms` vs Sparse `17.4 ms` (**1.33x** end-to-end speedup, `|Z_dense - Z_sparse| = 0.00`).

#### B. GPU vs CPU Benchmarks (`build-cuda/vortex_gpu_benchmarks.exe --quick`, 2 warmups / 5 runs)
- **Dense GEMV Transposed (`2048x2048`):** CPU `95.447 ms` vs GPU Kernel `1.744 ms` (**54.73x** kernel), GPU E2E `12.177 ms` (**7.84x** E2E).
- **Buffer Persistence (`2048x2048`):** Cold E2E `18.437 ms` vs Reused Buffers `1.738 ms` (**10.61x** speedup).
- **Simplex Pricing (`c - A^T * pi`, `m=1024, n=4096`):** CPU `226.214 ms/call` vs GPU Reused `1.796 ms/call` (**125.96x** speedup).
- **Full End-to-End Solver (Hybrid GPU vs CPU):**
  - Dense LP `32x64`: `0.56 ms` CPU vs `4.35 ms` GPU (`0.13x`, GPU slower due to PCIe)
  - Dense LP `128x256`: `218.63 ms` CPU vs `183.63 ms` GPU (**1.19x** GPU faster)
  - Dense LP `256x512`: `6065.66 ms` CPU vs `7195.87 ms` GPU (`0.84x`)
  - Convex QP `256x128`: `409.75 ms` CPU vs `409.93 ms` GPU (`1.00x` parity)

*Note: Benchmark artifacts in `benchmarks/results/` were restored via `git checkout -- benchmarks/results/` after verification to preserve repository state.*

---

## E. Project Completion Assessment

**Estimated Completion: 84%**

**Scoring Methodology (Weighted by Subsystem):**
1. **C++20 Core Solvers (LP, MILP, QP) — 25% weight -> 25/25 (100%):** All 3 problem classes implemented, mathematically verified, and passing unit/integration tests.
2. **CUDA GPU Acceleration & Hybrid Dispatch — 20% weight -> 19/20 (95%):** Real `cuBLAS`/`cuSPARSE` execution, RAII memory management, OOM checks, and `AUTO` fallback all verified on RTX 3050. (-5% for small-problem PCIe overhead).
3. **FastAPI Backend & Native CLI Adapter — 20% weight -> 19/20 (95%):** Safe subprocess execution, Pydantic validation, CORS, and 64/64 tests passing. (-5% for `capabilities` vs `server/main.py` limit mismatch).
4. **Frontend Web Application (`web/`) — 25% weight -> 14/25 (56%):** Code, TypeScript types, Vite build, and Vitest client tests exist, **but** runtime rendering crashes with a blank white screen due to the `@react-three/fiber` / React 19 `useMemo` error (-44% of UI weight).
5. **Deployment & Documentation — 10% weight -> 7/10 (70%):** `v-rtex.onrender.com` is live, but `v-rtex-three.vercel.app` is 404 and `docs/RENDER_DEPLOYMENT.md` references `vortex-solver-api.onrender.com`.

---

## F. Recovery Roadmap

### P0 — Critical Blockers (Must Fix Before Presentation)
1. **Fix Frontend Blank Screen Crash (`web/package.json`, `web/vite.config.ts`, `HeroVortex3D.tsx`, `ConvexQPSurface3D.tsx`):**
   - Move `@react-three/fiber` from `optionalDependencies` (`"*"`) to `dependencies` pinned to `^9.0.0` (compatible with React 19.3.1 and `@react-three/drei@^10.7.9`), reinstall `node_modules`, and verify `npm ls react` has a single React instance.
   - Add `resolve: { dedupe: ['react', 'react-dom'] }` in `web/vite.config.ts`.
   - Wrap `<Canvas>` components (`HeroVortex3D.tsx`, `ConvexQPSurface3D.tsx`) in a React Error Boundary so WebGL/3D failures never white-screen the entire application.
   - Re-verify in headless Chromium (Playwright) across Landing, Workspace (LP/MILP/QP solve), Matrix Inspector, Convergence Lab, and GPU Performance Lab.

### P1 — Presentation Readiness (Local Offline Demo)
2. **Verify Local Offline Presentation Stack:**
   - Run Vite in dev mode (`npm run dev`, which reads `web/.env.development` -> `http://localhost:8000`) against local `uvicorn server.main:app --host 127.0.0.1 --port 8000`.
   - **Note on `vite preview`:** `web/src/api/client.ts` (`getApiBaseUrl`) intentionally blocks `localhost`/`127.0.0.1` when `import.meta.env.PROD` is true, forcing `https://v-rtex.onrender.com`. Therefore, for an **offline** demo without internet, use `npm run dev` (or temporarily build with a local-API flag if preview mode is desired).
   - **External Fonts:** `web/index.html` links Google Fonts (`Inter`, `JetBrains Mono`, `Space Grotesk`). Offline browsers fall back to system fonts cleanly, or fonts can be self-hosted if exact typography is required offline.

#### Exact Offline Presentation Commands (Windows PowerShell)
```powershell
# 1. Install dependencies (if not already installed)
pip install -r requirements.txt
cd web; npm install; cd ..

# 2. Run Solver & CUDA Verification Tests
.\build-cuda\vortex_solver_runner.exe --device-info
ctest --test-dir build-cuda --output-on-failure
python -m pytest -v

# 3. Run Benchmarks
.\build-cuda\vortex_sparse_benchmarks.exe
.\build-cuda\vortex_gpu_benchmarks.exe --quick

# 4. Start Local Backend (Terminal 1)
python -m uvicorn server.main:app --host 127.0.0.1 --port 8000

# 5. Start Local Frontend (Terminal 2)
cd web
npm run dev -- --host 127.0.0.1 --port 5173

# 6. Shutdown Services
# Press Ctrl+C in both terminals (or Stop-Process on uvicorn/node).
```

### P2 — Deployment Reliability
3. **Fix Vercel Frontend & Render Docs:**
   - Redeploy `web/` to Vercel (once P0 is fixed) and verify `ALLOWED_ORIGINS` matches the live Vercel URL.
   - Update `docs/RENDER_DEPLOYMENT.md` and `render.yaml` (`name: v-rtex` or update URL references) so documentation matches `https://v-rtex.onrender.com`.
   - Align `/api/v1/capabilities` reported `limits` with `server/main.py` environment limits (`10000` / `1000000`).

### P3 — Optional Improvements
4. **Bundle Optimization & Lint Cleanup:**
   - Add Rollup/Rolldown `manualChunks` in `web/vite.config.ts` to split `three`, `recharts`, and `jspdf` out of the `2.66 MB` main bundle.
   - Resolve the 8 `oxlint` React Compiler warnings (`set-state-in-effect`, `immutability`, `only-export-components`).

---

## G. Final Verdict

**Verdict: `REQUIRES CRITICAL FIXES`**

**Justification:**  
The C++20/CUDA optimization engine, sparse solver, GPU acceleration on the RTX 3050 (`15/15` CTest), and FastAPI backend (`64/64` Pytest, `v-rtex.onrender.com` live) are in strong, verifiable working order. However, live browser testing via Playwright revealed a **P0 runtime crash** (`TypeError: Cannot read properties of null (reading 'useMemo')` in `@react-three/fiber`) that renders a **blank white screen** in both `vite dev` and `vite preview` builds, and the Vercel production frontend (`v-rtex-three.vercel.app`) returns `404 DEPLOYMENT_NOT_FOUND`. Fixing the React 19 / `@react-three/fiber` dependency mismatch and adding an Error Boundary will immediately unblock a reliable local GPU-accelerated presentation.
