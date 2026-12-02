# VORTEX — Verified Benchmark & Test Results

**Measured Date:** 2026-12-02  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (CC 8.6, 16 SMs, 4096 MiB VRAM, Driver 621.47, CUDA 13.4) | AMD Ryzen 5 6600H (6 Cores, 12 Threads) | Windows x86_64  
**Compiler:** MSVC 1951 / CUDA Runtime 13040 (Release)

---

## 1. Automated Test Suites

| Suite | Command | Result | Duration |
| :--- | :--- | :--- | :--- |
| **Native C++20 / CUDA** | `ctest --test-dir build-cuda --output-on-failure` | **15 / 15 PASS** | `20.99s–25.56s` |
| **Python FastAPI & Integration** | `python -m pytest -v` | **64 / 64 PASS** | `6.63s` |
| **Frontend Unit Tests** | `cd web && npm test` | **13 / 13 PASS** | `~1.04s` |
| **Frontend Production Build** | `cd web && npm run build` | **PASS (0 errors)** | `1.81s` |
| **Playwright E2E (Dev & Preview, Offline)** | `python tests\e2e_playwright_verify.py` | **16 / 16 PASS** (8/8 dev, 8/8 preview) | — |

---

## 2. Sparse Matrix & SpMV Benchmarks (`.\build-cuda\vortex_sparse_benchmarks.exe`)

### Memory Storage Audit (Dense vs CSR Logical)
| Dimension | Sparsity | NNZ | Dense (KiB) | CSR Logical (KiB) | Savings |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `100 × 100` | 89.8% | 1,011 | 78.125 | 16.586 | **4.7×** |
| `500 × 500` | 95.0% | 12,459 | 1,953.1 | 198.6 | **9.8×** |
| `1000 × 1000` | 98.0% | 19,973 | 7,812.5 | 319.9 | **24.4×** |
| `2000 × 2000` | 99.5% | 19,951 | 31,250.0 | 327.4 | **95.5×** |

### CPU SpMV Density Spectrum (`1000 × 1000`)
| Density | Sparsity | NNZ | Dense Median (µs) | CSR Median (µs) | CSC Median (µs) | CSR Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 100% | 0.0% | 1,000,000 | 731.9 | 792.8 | 1,128.7 | 0.92× |
| 50% | 50.0% | 499,610 | 697.9 | 342.3 | 549.0 | 2.04× |
| 10% | 90.0% | 99,970 | 703.4 | 50.8 | 108.2 | **13.85×** |
| 2% | 97.9% | 20,032 | 699.2 | 8.4 | 23.1 | **83.39×** |
| 0.5% | 99.5% | 4,961 | 701.2 | 3.5 | 6.0 | **198.31×** |
| 0.2% | 99.8% | 1,007 | 736.5 | 1.3 | 1.8 | **562.67×** |

### End-to-End Sparse LP (`100 × 100`, 97% sparse, 70 iterations)
- Dense Revised Simplex: `23.1 ms` ($Z^* = 1015.0$)
- Sparse Revised Simplex: `17.4 ms` ($Z^* = 1015.0$)
- **End-to-End Speedup:** **1.33×** (`|Z_dense - Z_sparse| = 0.00`)

---

## 3. GPU vs CPU Benchmarks (`.\build-cuda\vortex_gpu_benchmarks.exe --quick`, 2 warmups / 5 runs)

### Dense GEMV (cuBLAS FP64)
| Case | CPU (ms) | GPU Kernel (ms) | GPU E2E (ms) | Kernel Speedup | E2E Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `128×128` Normal | 0.008 | 0.016 | 0.092 | 0.48× | 0.09× |
| `512×512` Transposed | 1.692 | 0.161 | 1.083 | 10.52× | **1.56×** |
| `1024×1024` Transposed | 7.957 | 0.469 | 3.306 | 16.97× | **2.41×** |
| `2048×2048` Transposed | 95.447 | 1.744 | 12.177 | **54.73×** | **7.84×** |

### Buffer Persistence & Simplex Pricing (`c - A^T π`)
- **Buffer Reuse (`2048×2048`):** Cold E2E `18.437 ms` vs Reused `1.738 ms` (**10.61×** speedup).
- **Simplex Pricing (`256×1024`):** CPU `1.562 ms` vs GPU Reused `0.155 ms` (**10.06×**).
- **Simplex Pricing (`512×2048`):** CPU `20.835 ms` vs GPU Reused `1.027 ms` (**20.28×**).
- **Simplex Pricing (`1024×4096`):** CPU `226.214 ms` vs GPU Reused `1.796 ms` (**125.96×**).

### Full End-to-End Hybrid Solver (LP & Convex QP)
| Solver & Dimension | CPU (ms) | GPU Hybrid (ms) | E2E Ratio | Iterations |
| :--- | :--- | :--- | :--- | :--- |
| Dense LP `32×64` | 0.56 | 4.35 | 0.13× (PCIe bound) | 38 |
| Dense LP `128×256` | 218.63 | 183.63 | **1.19×** | 287 |
| Dense LP `256×512` | 6,065.66 | 7,195.87 | 0.84× | 1,330 |
| Sparse LP `200×400` (98% sparse) | 1,050.11 | 1,149.65 | 0.91× | 563 |
| Convex QP `32×16` | 0.44 | 8.37 | 0.05× | 9 |
| Convex QP `256×128` | 409.75 | 409.93 | 1.00× (Parity) | 11 |
