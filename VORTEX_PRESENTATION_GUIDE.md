# VORTEX — Live Technical Presentation Guide

**Target Architecture (Offline GPU Mode):**  
`Frontend (Vite :5173 or :4173) -> Local FastAPI (:8000) -> Native C++20/CUDA Solver (RTX 3050 SM_86) -> Results`

---

## 1. Quick Start & Shutdown Commands (Windows PowerShell)

### Start Offline Presentation Stack
```powershell
# Recommended: Vite Dev Server (:5173) + Local FastAPI (:8000) with RTX 3050 CUDA
.\start-vortex.ps1

# Alternative: Local Production Build & Preview (:4173) + Local FastAPI (:8000)
.\start-vortex.ps1 -Mode preview
```

### Verify All Tests & Hardware Before Going Live
```powershell
.\verify-vortex.ps1
# Or include live sparse & GPU benchmarks:
.\verify-vortex.ps1 -IncludeBenchmarks
```

### Stop All Local Services
```powershell
.\stop-vortex.ps1
```

---

## 2. GPU & Hardware Verification

Verify the RTX 3050 Laptop GPU is detected by the native solver before the demo:
```powershell
.\build-cuda\vortex_solver_runner.exe --device-info
```
Expected fields:
- `"cuda_available": true`
- `"name": "NVIDIA GeForce RTX 3050 Laptop GPU"`
- `"compute_capability": "8.6"`
- `"multiprocessor_count": 16`

In the web UI top navbar, confirm the status badge reads: **`API ONLINE · CUDA SM_86`**.

---

## 3. Recommended Demonstration Scenarios

### Scenario 1: Linear Programming (Known Analytical Optimum)
1. Open **Solver** tab.
2. Select preset **`SIH26119 Benchmark LP (Dense)`** (or **`Two-Phase Simplex LP`**).
3. Select backend **`CPU`** (or **`AUTO`**) and click **`RUN NATIVE SOLVER`**.
4. **Expected Result:**
   - Status: **`OPTIMAL`**
   - Objective $Z^* = \mathbf{36.000000}$ at $x^* = (2.0, 6.0)$
   - Iterations: `2`, Primal Residual: `0.00e+0`

### Scenario 2: Convex Quadratic Programming (Verified Hybrid GPU Execution)
1. In **Solver** tab, select preset **`Constrained Convex Portfolio QP`**.
2. Select backend **`GPU`** and click **`RUN NATIVE SOLVER`**.
3. **Expected Result:**
   - Status: **`OPTIMAL`**
   - Objective $Z^* = \mathbf{-7.250000}$ at $x^* \approx (1.0, 2.5)$
   - Executed Backend: **`HYBRID (GPU Iterations / CPU Factorization)`** (`Requested: GPU`)
   - Open **Convergence** tab to show the primal/dual/duality-gap convergence trajectory and 3D Convex QP Paraboloid Surface.

### Scenario 3: MILP Branch-and-Bound (0-1 Binary Knapsack)
1. Select preset **`0-1 Binary Knapsack MILP`** (Backend: `CPU`).
2. Click **`RUN NATIVE SOLVER`**.
3. **Expected Result:**
   - Status: **`OPTIMAL`**
   - Objective $Z^* = \mathbf{90.000000}$ ($x_2 = 1, x_4 = 1$, exact integer satisfaction).

### Scenario 4: Sparse Matrix & GPU Performance Benchmarks
1. Open the **Performance** tab to show the empirical Phase 8E dataset (`33` records on RTX 3050 + Ryzen 5 6600H).
2. Or run live in terminal:
   ```powershell
   .\build-cuda\vortex_sparse_benchmarks.exe
   .\build-cuda\vortex_gpu_benchmarks.exe --quick
   ```

---

## 4. Scientifically Accurate Performance Claims (Do Not Overstate)

- **Hybrid Execution Model:** GPU acceleration offloads iterative matrix-vector operations (`cuBLAS` FP64 GEMV, `cuSPARSE` CSR SpMV) to the RTX 3050 while basis LU / KKT factorizations remain on the CPU host (`HYBRID` mode).
- **Small-Problem PCIe Crossover:** For small matrices ($< 256 \times 256$), PCIe transfer latency makes GPU slower than CPU (`0.13x–0.84x`). VORTEX's `AUTO` scheduler routes small problems to CPU cache.
- **Verified Speedups (Measured 2026-12-02):**
  - Sparse CSR Memory Savings: **4.7× to 95.5×** (`100×100` @ 89.8% sparse to `2000×2000` @ 99.5% sparse).
  - CPU CSR SpMV Speedup (`1000×1000`): **83.39×** at 97.9% sparse, **198.31×** at 99.5% sparse.
  - GPU Simplex Pricing (`1024×4096`, reused buffers): **125.96×** (`226.21 ms` CPU -> `1.80 ms` GPU).
  - GPU Dense GEMV Transposed (`2048×2048`): **54.73×** kernel / **7.84×** end-to-end.

---

## 5. Troubleshooting & Backup Strategy

- **Port Conflict (`8000` / `5173` / `4173` already in use):** Run `.\stop-vortex.ps1` and re-run `.\start-vortex.ps1`.
- **Browser shows `API OFFLINE`:** Ensure FastAPI is running on `http://127.0.0.1:8000` and click **Retry** in the navbar.
- **WebGL Disabled / Projector Driver Issue:** VORTEX automatically activates `WebGLErrorBoundary` (`[GPU SCULPTURE STANDBY]`) so the solver workspace, charts, and results remain 100% functional.
- **CLI Backup Demo (Zero Browser Dependency):**
  ```powershell
  $qp = '{"solver_type":"QP","sense":"MINIMIZE","backend":"GPU","Q":[[2,0],[0,2]],"c":[-2,-5],"A":[[1,-1],[1,2],[-1,0],[0,-1]],"b":[2,6,0,0]}'
  $qp | .\build-cuda\vortex_solver_runner.exe --stdin --stdout
  ```
