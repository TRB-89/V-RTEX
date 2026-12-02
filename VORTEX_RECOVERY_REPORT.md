# VORTEX — Production Recovery & Presentation Readiness Report

**Recovery Date:** 2026-12-02  
**Branch:** `phase-9-ui`  
**Status:** **LOCAL GPU PRESENTATION READY** (Remote Vercel redeployment pending user approval)

---

## 1. Root Causes Confirmed

1. **P0 — Frontend Blank White Screen (`TypeError: Cannot read properties of null (reading 'useMemo')`):**
   - `web/package.json` listed `"@react-three/fiber": "*"` under `optionalDependencies` instead of `dependencies` pinned to v9 (`^9.8.2`) for React `19.3.1` + `@react-three/drei@^10.7.9`.
   - `HeroVortex3D.tsx` and `ConvexQPSurface3D.tsx` lacked a React Error Boundary (`WebGLErrorBoundary`), so any Three.js/WebGL failure unmounted the entire React tree.
2. **P0 — QP/MILP Result Rendering Crash (`TypeError: Cannot read properties of null (reading 'toExponential')`):**
   - Discovered during Playwright E2E testing: FastAPI's `SolveResponseV1` Pydantic model serializes unset `Optional[float] = None` fields as JSON `null`.
   - `ResultsInspector.tsx` and `ConvergenceLab.tsx` checked `!== undefined` instead of `!= null`, causing `null.toExponential(2)` to crash the page when solving QP or MILP problems.
3. **P1 — Offline Production Preview Blocked by `getApiBaseUrl()` & CORS:**
   - `web/src/api/client.ts` forcibly overrode `localhost` / `127.0.0.1` to `https://v-rtex.onrender.com` whenever `import.meta.env.PROD` was true.
   - `server/main.py` default `ALLOWED_ORIGINS` omitted `http://localhost:4173` and `http://127.0.0.1:4173` (`vite preview`).
   - `web/index.html` loaded Google Fonts externally (`fonts.googleapis.com`).
4. **P2 — Remote API URL & Limits Mismatch:**
   - `render.yaml` (`name: vortex-solver-api`) and `docs/RENDER_DEPLOYMENT.md` referenced `https://vortex-solver-api.onrender.com` (`404 Not Found`), whereas the actual live Render service is `https://v-rtex.onrender.com` (`200 OK`).
   - `/api/v1/capabilities` reported C++ binary limits (`50000` / `25000000`) instead of FastAPI's enforced validation limits (`10000` / `1000000`).

---

## 2. Files Modified & Created

### Modified Files
- `web/package.json` & `web/package-lock.json` — Moved `@react-three/fiber` (`^9.8.2`) and `@react-three/drei` (`^10.7.9`) to `dependencies`; added `@fontsource/inter`, `@fontsource/jetbrains-mono`, `@fontsource/space-grotesk` for 100% offline fonts.
- `web/vite.config.ts` — Added `resolve.dedupe: ['react', 'react-dom']` and `build.rolldownOptions.output.manualChunks` (`vendor-three`, `vendor-charts`, `vendor-pdf`, `vendor-gsap`).
- `web/index.html` & `web/src/main.tsx` — Removed external Google Fonts `<link>` tags; imported bundled `@fontsource` CSS weights locally.
- `web/src/App.tsx` — Lazy-loaded `MatrixInspector`, `ConvergenceLab`, and `GpuPerformanceLab` with `Suspense`.
- `web/src/components/HeroVortex3D.tsx` & `web/src/components/ConvexQPSurface3D.tsx` — Wrapped 3D `<Canvas>` in `WebGLErrorBoundary` and added `THREE.WebGLRenderer` try/catch fallback.
- `web/src/components/ResultsInspector.tsx` & `web/src/components/ConvergenceLab.tsx` — Fixed `!= null` guards on nullable numeric fields; added `Requested` vs `Executed` backend display and formulation/sparsity strip.
- `web/src/components/OptimizationWorkspace.tsx` — Added `if (isSolving) return;` duplicate submission guard.
- `web/src/api/client.ts` & `web/src/api/__tests__/client.test.ts` — Honored explicit `VITE_API_BASE_URL` / `localStorage` overrides in production builds; added idempotent `getWithColdStartRetry` for `GET` health/capabilities (never retrying `POST /solve`).
- `server/main.py` — Added `localhost:4173` & `127.0.0.1:4173` to default `ALLOWED_ORIGINS`; synchronized `/api/v1/capabilities` `limits` with `MAX_VARIABLES_LIMIT`, `MAX_CONSTRAINTS_LIMIT`, and `MAX_ELEMENTS_LIMIT`.
- `render.yaml` & `docs/RENDER_DEPLOYMENT.md` — Aligned service name and URLs to `https://v-rtex.onrender.com`.

### Created Files
- `web/src/components/WebGLErrorBoundary.tsx`
- `start-vortex.ps1`, `stop-vortex.ps1`, `verify-vortex.ps1`
- `tests/e2e_playwright_verify.py`
- `VORTEX_HEALTH_AUDIT.md`, `VORTEX_RECOVERY_REPORT.md`, `VORTEX_PRESENTATION_GUIDE.md`, `VORTEX_BENCHMARK_RESULTS.md`

---

## 3. Before-and-After Status

| Check | Before Recovery | After Recovery |
| :--- | :--- | :--- |
| **Vite Dev (`:5173`) Browser Render** | FAIL (`useMemo` null crash, blank screen) | **PASS** (0 page errors, `API ONLINE · CUDA SM_86`) |
| **Vite Preview (`:4173`) Browser Render** | FAIL (`useMemo` null crash + Render CORS) | **PASS** (0 page errors, offline local API) |
| **QP / MILP Result Rendering** | FAIL (`null.toExponential` crash) | **PASS** (LP `36`, QP `-7.25` HYBRID, MILP `90`) |
| **Offline External Network Test** | External Google Fonts + Render API | **PASS** (0 external requests) |
| **Initial JS Bundle Size** | `2,662.89 kB` (`733.70 kB` gzip) | **`318.85 kB`** (`92.27 kB` gzip) — **88% smaller** |
| **Native CTest (`build-cuda`)** | 15/15 PASS | **15/15 PASS** |
| **Python Pytest** | 64/64 PASS | **64/64 PASS** |
| **Frontend Vitest** | 13/13 PASS | **13/13 PASS** |
| **Playwright E2E (`dev` & `preview`)** | Not present / failing | **16/16 checks PASS** (8/8 dev + 8/8 preview) |

---

## 4. Remaining Limitations & Deployment Readiness

- **Remote Render API (`https://v-rtex.onrender.com`):** Live and serving `200 OK`, but runs on Render Free Tier (CPU-only, `cuda.available: false`, 15-min inactivity spin-down with 30–50s cold boot).
- **Remote Vercel Frontend (`https://v-rtex-three.vercel.app`):** Currently returns `404 DEPLOYMENT_NOT_FOUND`; ready for redeployment upon user approval using the verified `web/` production build.
- **MILP Backend:** Branch-and-Bound executes on CPU host by design (documented in `README.md` and `/api/v1/capabilities`).

## 5. Final Verdict

**LOCAL PRESENTATION READY.**  
All P0 runtime crashes are resolved, all automated native/Python/frontend/Playwright regression gates pass, and the local offline GPU stack (`Frontend -> Local FastAPI -> C++20/CUDA RTX 3050`) is verified and reproducible via `.\start-vortex.ps1`.
