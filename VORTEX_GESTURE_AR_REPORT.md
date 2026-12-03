# VØRTEX SPATIAL — Gesture-Controlled AR Measurement Report

**Date:** 2026-12-03  
**Branch:** `phase-9-xr`  
**Commit:** `7c42186`  
**HTTPS Preview URL:** `https://vortex-iv310php1-tarun-r.vercel.app`  
**Preserved Production URL:** `https://vortex-eta-wheat.vercel.app` (untouched)  
**Backend API URL:** `https://v-rtex.onrender.com`

---

## 1. Technology & Offline Bundling

- **Hand Tracking:** `@mediapipe/tasks-vision@1.2.3` (`HandLandmarker`, 2 hands, 21 landmarks/hand, GPU delegate with automatic CPU fallback).
- **Local Bundled Assets (Zero External CDNs):**
  - `web/public/mediapipe/hand_landmarker.task` (7.8 MB)
  - `web/public/mediapipe/wasm/vision_wasm_internal.{js,wasm}` & `vision_wasm_module_internal.{js,wasm}`
- **Single-Stream Privacy:** Reuses one local `getUserMedia` stream for both ARToolKit5 marker calibration and MediaPipe hand inference; never uploads camera frames; releases `HandLandmarker` (`close()`) and all `MediaStreamTrack`s on stop or unmount.

---

## 2. Gesture Recognition & Measurement Engine

- **Gesture Engine (`web/src/utils/handGestures.ts`):**
  - `LandmarkSmoother`: EMA temporal filter (`alpha = 0.45`) across all 21 landmarks.
  - Scale-invariant pinch detection (`dist(thumb_tip[4], index_tip[8]) / dist(wrist[0], middle_mcp[9])`) with hysteresis (`< 0.34` enter, `> 0.48` exit).
  - `GestureStateMachine`: 600 ms pinch cooldown (`CAPTURE_POINT`), 450 ms `OPEN_PALM` hold (`CONFIRM_MEASUREMENT`), 800 ms `CLOSED_FIST` hold (`RESET_MEASUREMENT`).
- **Coordinate Mapping & Modes (`web/src/utils/spatialGeometry.ts`, `SpatialLab.tsx`):**
  - `normalizedLandmarkToImageCoords` handles mirrored/unmirrored video alignment, then projects fingertip selection onto the calibrated physical plane via `applyHomography(imageToPlane, pt)` (never using MediaPipe depth or hand size as physical scale).
  - **Calibration:** Hiro marker (`computePlanarHomography`) OR Manual 4-corner rectangle / A4 sheet (`210 × 297 mm` via `computeRectangularHomography`).
  - **Modes:** `Distance` (single-hand pinch or simultaneous `Two-Hand Mode`), `Rectangle` (`validateRectangleCornersMm`), `Polygon`, and `Room` with confirmed history and one-click transfer to **Room Length / Width / Height** and **MILP Purchasing Optimization**.

---

## 3. Verification Results

- **Vitest (`cd web && npm test`):** **32 / 32 PASS** (including `handGestures.test.ts` and `spatialGeometry.test.ts`).
- **Oxlint (`cd web && npm run lint`):** **0 errors**.
- **Production Build (`cd web && npm run build`):** **PASS** (`3.00s`, `SpatialLab` chunk `205.05 kB` / `58.99 kB` gzip).
- **Playwright E2E (`http://127.0.0.1:4173/` → Local FastAPI `:8000`):**
  - Local MediaPipe WASM + `hand_landmarker.task` loaded (`200 OK`) with external requests blocked: **PASS**.
  - Hiro calibration (`CAMERA ACTIVE` → `TRACKING ACTIVE`), 2-point measurement, `Confirm`, `Confirmed Measurements` history (`→ Length`), `Stop Camera` (`track.stop()`), MILP (`STATUS: OPTIMAL`), and LP regression (`OPTIMAL`, `36`): **PASS** (`0` page errors).
- **Render CORS Preflight (`https://v-rtex.onrender.com`):** Verified `200 OK` for `https://vortex-iv310php1-tarun-r.vercel.app`.

---

## 4. Physical Webcam Verification Status

- **Physical Ruler Test (10 cm, 20 cm, 30 cm):** **Pending** real-world laptop webcam & printed marker/A4 test. Synthetic/unit tests verify the math and pipeline, and are not reported as physical measurement accuracy.
