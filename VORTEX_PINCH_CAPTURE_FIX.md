# VØRTEX Spatial — Pinch-to-Point Capture Fix Report

**Branch:** `phase-9-xr`  
**Fix Commit:** `0f4378c`  
**Updated Vercel Preview URL:** https://vortex-5xm9y64ne-tarun-r.vercel.app (Deployment ID: `dpl_8jQQZuKPDxN2YTgLiP5Zx3cXN8Dc`)  
**Production URL (Preserved Untouched):** https://vortex-eta-wheat.vercel.app  
**Render Backend:** https://v-rtex.onrender.com (CORS preflight `200`, `Access-Control-Allow-Origin: https://vortex-5xm9y64ne-tarun-r.vercel.app`)

---

## 1. Confirmed Root Causes

Tracing `Hand detected → Pinch recognized → Capture event emitted → Coordinates transformed → Point stored → Overlay rendered` revealed four defects:

1. **Silent Calibration Guard (`SpatialLab.tsx`):**
   - `capturePointFromImageCoord` returned early whenever `!latestHomographyRef.current?.valid`, and `drawFrameOverlay` only rendered points when `homography?.valid` was true.
   - When using Gesture AR with a real laptop webcam without a physical Hiro marker (or during transient marker loss), every pinch capture was silently discarded.
2. **Async Ref Lag (`SpatialLab.tsx`):**
   - `pointsMmRef` was updated via `useEffect`, causing stale ref reads in `rAF` and rapid consecutive-hand captures.
3. **Letterbox Coordinate Offset (`SpatialLab.tsx`):**
   - `handleCanvasClick` mapped `clientX/Y` against `canvas.getBoundingClientRect()` without accounting for `object-contain` letterbox margins when the fullscreen viewport aspect ratio differed from the video stream.
4. **Gesture State Conflict & Transient Dropout Reset (`handGestures.ts`):**
   - `DualHandTracker.update` immediately reset `GestureStateMachine` on a single missed frame, which could re-arm `lastGesture` on a 1-frame flicker.
   - `OPEN_PALM` (`CONFIRM_MEASUREMENT`) and `CLOSED_FIST` (`RESET_MEASUREMENT`) could begin accumulating immediately after pinch release.

---

## 2. Implemented Fixes

### 2.1 Persistent Calibrated + Uncalibrated Point Pipeline (`web/src/components/SpatialLab.tsx`, `web/src/utils/spatialGeometry.ts`)
- Replaced `pointsMm` / `pointsMmRef` with `CapturedMeasurementPoint` (`{ id, imgPt, planeMm, source, capturedAtMs }`) backed by a synchronously updated `capturedPointsRef`.
- `capturePointFromImageCoord` now captures points **regardless of calibration state**:
  - **Calibrated:** stores both `imgPt` and `planeMm`, renders metric edge lengths, perimeter, and area.
  - **Uncalibrated:** stores `imgPt` (`planeMm: null`), renders glowing dots (`A, B, C, D`), connecting edges, translucent electric-blue polygon fill (`rgba(37, 20, 237, 0.25)`), and displays `CALIBRATION REQUIRED FOR METRIC AREA` without fabricating metric measurements.
- Added `analyzeImagePolygon(imgPts)` and `clientPointToVideoImageCoords(clientX, clientY, rect, videoWidth, videoHeight)` in `web/src/utils/spatialGeometry.ts`, plus dynamic `video.videoWidth` / `video.videoHeight` sync in `tick()`.

### 2.2 Rising-Edge Pinch & Gesture Conflict Prevention (`web/src/utils/handGestures.ts`, `web/src/components/SpatialLab.tsx`)
- Added `pinchEvent: 'NONE' | 'ENTER' | 'RELEASE'` to `GestureEventResult` and `TrackedHandOutput`.
- Added `postPinchSuppressMs` (`600 ms`) in `GestureStateMachine` to suppress `OPEN_PALM` / `CLOSED_FIST` hold timers during pinch release.
- Added `missingGraceMs` (`150 ms`) in `DualHandTracker` so brief 1-frame MediaPipe dropouts do not re-trigger held pinches.
- Enforced pinch priority in `tick()` (`dual.captureOrder.length > 0` skips confirm/reset) and restricted `CONFIRM_MEASUREMENT` to completed valid calibrated measurements.

### 2.3 Toggleable Diagnostic Debug HUD (`web/src/components/SpatialLab.tsx`)
- Added `DEBUG HUD` toggle (available in both normal toolbar and fullscreen HUD) rendering `data-testid="spatial-debug-hud"` with:
  - Detected hand count, Left/Right gestures, Left/Right pinch enter/release events, Left/Right fingertip coordinates, last capture event, calibration validity, captured point count, polygon validity, and any rejected capture reason (preventing silent failures).

---

## 3. Verification Results

### 3.1 Vitest, Oxlint & Production Build (`web/`)
- **Vitest (`npm test`):** `Test Files  5 passed (5) | Tests  36 passed (36)`
  - Added tests in `web/src/utils/__tests__/handGestures.test.ts` (held-pinch non-retrigger, 1-frame dropout grace, post-pinch open-palm conflict suppression) and `web/src/utils/__tests__/spatialGeometry.test.ts` (`analyzeImagePolygon` and `clientPointToVideoImageCoords` letterboxed `1920x1080` fullscreen mapping).
- **Oxlint (`npx oxlint --quiet src`):** `Found 12 warnings and 0 errors.` *(Running `npm run lint` across `public/mediapipe/wasm/` reports 2 pre-existing third-party `GLctx.useProgram` errors in MediaPipe's minified WASM JS; `src/` has 0 errors.)*
- **Vite Build (`npm run build`):** `✓ built in 2.74s` (`dist/assets/SpatialLab-Bk6h1NQ8.js 226.40 kB │ gzip: 64.13 kB`).

### 3.2 Playwright Gesture-Pipeline E2E Verification
Driven via `vortex:hand-frame` -> `DualHandTracker` -> `capturePointFromImageCoord` -> `capturedPoints` -> `drawFrameOverlay` against local `uvicorn` (`:8000`) and `vite preview` (`:4173`):
- Left-hand pinch captured Point A; held pinch across 4 additional frames created no extra points; Point A persisted after hand left the frame.
- Right-hand pinch captured Point B; subsequent Left/Right pinches captured C and D, auto-closing the polygon with translucent electric-blue fill (verified via `getImageData(320, 240)` -> `{ r: 166, g: 138, b: 247, a: 255 }`) and `CALIBRATION REQUIRED FOR METRIC AREA`.
- `Undo` and `Reset` verified.
- Calibrated 4-point pinch capture (`TRACKING ACTIVE` with synthetic `/ar/hiro.png`) -> `4/4 — Area captured` -> `USE MEASURED AREA` -> `Optimize Purchasing (MILP)` -> `STATUS: OPTIMAL`.
- `Stop Camera` invoked `MediaStreamTrack.stop()`.
- `0` uncaught `pageerror` exceptions.

### 3.3 Pending Physical Webcam Verification
- Real-world laptop webcam testing with physical Left/Right hand pinches and physical Hiro marker calibration on https://vortex-5xm9y64ne-tarun-r.vercel.app remains to be verified manually by the user.
