# VORTEX — Webcam AR (ARToolKit5 Hiro Marker) Integration Report

**Date:** 2026-12-03  
**Branch:** `phase-9-xr`  
**Commit:** `673a5c4`  
**HTTPS Preview URL:** `https://vortex-2q77upd0v-tarun-r.vercel.app`  
**Preserved Production URL:** `https://vortex-eta-wheat.vercel.app` (untouched)  
**Backend API URL:** `https://v-rtex.onrender.com` (CORS regex authorizes `https://vortex-2q77upd0v-tarun-r.vercel.app`)

---

## 1. Architecture & Dependency Isolation

- **Marker Tracking Engine:** `@ar-js-org/artoolkit5-js@0.3.2` (`ARController.initWithDimensions`, `loadMarker`, `getCameraMatrix`, `process`). Chosen over `@ar-js-org/ar.js` because `@ar-js-org/ar.js` pulls in `aframe@^1.6.0` and `three@^0.164.0`, which would conflict with `three@0.186.1` and `@react-three/fiber@9.8.2`.
- **Renderer Isolation:** [WebcamARView.tsx](file:///c:/Users/TRB/modified%20mindspace%20sdg/CrediAI/vortex/web/src/components/WebcamARView.tsx) creates an isolated `THREE.WebGLRenderer({ alpha: true, antialias: true })` overlaid on a local `<video>` element, completely separate from React Three Fiber.
- **Offline Bundled Assets (Zero External CDNs):**
  - `web/public/ar/camera_para.dat`
  - `web/public/ar/patt.hiro`
  - `web/public/ar/hiro.png` (also downloadable & printable directly from the UI)

---

## 2. Implemented Features

- **Separate Capability Indicators ([XRLab.tsx](file:///c:/Users/TRB/modified%20mindspace%20sdg/CrediAI/vortex/web/src/components/XRLab.tsx)):**
  - Immersive AR (`AR Supported` / `XR Unavailable`)
  - Immersive VR (`VR Supported` / `XR Unavailable`)
  - Webcam AR (`Webcam AR Available` / `Webcam AR Unavailable`) — remains available even when WebXR reports `XR UNAVAILABLE`.
- **`WEBCAM AR` Button & Live Statuses:**
  - `CAMERA ACTIVE`
  - `SEARCHING FOR MARKER`
  - `MARKER DETECTED`
  - `TRACKING LOST` (automatically hides the 3D QP surface when marker tracking is lost)
- **3D Mathematical Anchoring & Controls:**
  - Anchors the Convex QP paraboloid surface (`f(x) = 0.5 x^T Q x + c^T x`) and optimal solution sphere `x*` to `ev.data.matrixGL_RH` in real time.
  - Uses live 2-variable QP solver results when available, or clearly labelled Demonstration Preset (`Z* = -7.25` at `(1.0, 2.5)`).
  - Includes `Start Camera`, `Stop Camera`, `Reset`, `Download Hiro Marker`, and `Open Printable View`.
- **Privacy & Cleanup:** Camera frames are processed 100% locally on-device; all `MediaStreamTrack`s (`track.stop()`) and `ARController` / `WebGLRenderer` resources are released on `Stop Camera` or component unmount.

---

## 3. Verification Results

- **Vitest (`cd web && npm test`):** **20 / 20 PASS** (13 API client tests + 7 `xrCapabilities.test.ts` tests including `detectWebcamARAvailability`).
- **Oxlint (`cd web && npm run lint`):** **0 errors**.
- **Production Build (`cd web && npm run build`):** **PASS** (`2.52s`).
- **Playwright Verification (`http://127.0.0.1:4173/`):**
  - Synthetic Hiro marker video stream (`canvas.captureStream(15)` drawing `/ar/hiro.png`) detected by `ARToolKit5`: **`CAMERA ACTIVE` → `MARKER DETECTED` PASS**.
  - Camera track release on `Stop Camera` (`track.stop()`): **PASS**.
  - Webcam permission denied (`NotAllowedError`): **Handled cleanly, 0 page errors**.
  - Existing LP solver regression (`OPTIMAL`, `36`): **PASS**.
- **Physical Laptop Camera & Printed Marker Verification:** **Pending** real-world test with an actual laptop webcam and printed/phone Hiro marker on `https://vortex-2q77upd0v-tarun-r.vercel.app` (or local `.\start-vortex.ps1`).

