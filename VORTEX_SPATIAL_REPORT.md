# VØRTEX SPATIAL — AR Measurement & Construction Intelligence Report

**Date:** 2026-12-03  
**Branch:** `phase-9-xr`  
**Commit:** `710c749`  
**HTTPS Preview URL:** `https://vortex-k8zwqkw03-tarun-r.vercel.app`  
**Preserved Production URL:** `https://vortex-eta-wheat.vercel.app` (untouched)  
**Backend API URL:** `https://v-rtex.onrender.com`

---

## 1. Implementation Details

- **Planar Homography & Metric Geometry (`web/src/utils/spatialGeometry.ts`):**
  - Computes a $3 \times 3$ Direct Linear Transform (DLT) planar homography from the 4 detected Hiro marker corners (`ev.data.marker.vertex`) and user-entered physical marker width (`markerSizeMm`).
  - Validates calibration stability via polygon area and max pixel reprojection error (`<= 3.0 px`), rejecting degenerate/collinear corners.
  - Converts image clicks to metric plane coordinates (`mm`), calculates distances (`mm`, `cm`, `m`, `ft`), and computes Shoelace polygon area (`m²`, `ft²`) and perimeter (`m`).
  - Re-projects stored metric measurement points back into each live video frame so dimension lines and polygons track the physical plane.
- **Construction Material Estimator & MILP Formulation (`web/src/utils/constructionEstimator.ts`):**
  - Supports **Flooring & Tiles** (area-based preliminary tile count + wastage), **Paint** (net wall area after opening deductions, coats, coverage/L), and **Concrete** (slab volume & cost).
  - Includes the **Demonstration Preset**: `5m × 4m × 3m` room (`20 m²` floor, `60 m³` volume), `600×600 mm` tiles, `10%` wastage → `22.00 m²` required coverage.
  - Formulates genuine **MILP** purchasing optimization (`buildMaterialMilpPayload`) minimizing total supplier package cost subject to coverage, stock bounds, optional budget, and integer package quantities via `/api/v1/solve` (`backend: CPU`).
- **Lazy-Loaded Split-Screen UI (`SpatialLab.tsx`, `FloorPlan2D.tsx`, `Room3DPreview.tsx`):**
  - Wired into `Navbar.tsx` (`Spatial`) and lazy-loaded in `App.tsx` (`35.92 kB` / `9.72 kB` gzip).
  - Displays operational statuses: `CAMERA READY`, `CAMERA ACTIVE`, `CALIBRATION REQUIRED`, `TRACKING ACTIVE`, `TRACKING LOST`, `MEASUREMENT ESTIMATE`, `SOLVER CONNECTED`, and `OPTIMAL PLAN GENERATED`.
  - Releases all webcam `MediaStreamTrack`s on `Stop Camera` or component unmount; processes all frames 100% locally.

---

## 2. Verification Results

- **Vitest (`cd web && npm test`):** **26 / 26 PASS** (including `spatialGeometry.test.ts` and `constructionEstimator.test.ts`).
- **Oxlint (`cd web && npm run lint`):** **0 errors**.
- **Production Build (`cd web && npm run build`):** **PASS** (`2.54s`).
- **Playwright E2E (`http://127.0.0.1:4173/` → Local FastAPI `:8000`):**
  - Synthetic Hiro marker stream calibration (`CAMERA ACTIVE` → `TRACKING ACTIVE`) & 2-point planar distance measurement (`MEASUREMENT ESTIMATE`): **PASS**.
  - Camera track release (`track.stop()`): **PASS**.
  - Genuine MILP purchasing optimization (`5×4×3m`, `22.00 m²` coverage): **`OPTIMAL PLAN GENERATED`, `Status: OPTIMAL`, `Backend: CPU` PASS**.
  - 2D Floor Plan, 3D Room Preview, Mobile Responsive (`375×812` zero overflow), and LP regression (`OPTIMAL`, `36`): **PASS** (`0` page errors).
- **Render CORS Preflight (`https://v-rtex.onrender.com`):** Authorized for `https://vortex-k8zwqkw03-tarun-r.vercel.app`.

---

## 3. Physical Calibration Requirements & Remaining Limitations

- **Physical Accuracy Verification Pending:** Real-world ruler/tape-measure comparison across distances and viewing angles has not yet been performed in this automated environment; all camera-derived measurements must be verified with a physical tape measure before procurement.
- **Planar Assumption:** The reference Hiro marker and all measured points must lie on the same physical plane (floor or wall); single-webcam monocular 3D depth estimation is intentionally not claimed.
- **Tile Quantities:** Area-based tile counts are preliminary estimates, not verified cutting-layout solutions.
