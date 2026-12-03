import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import ARToolkitPackage from '@ar-js-org/artoolkit5-js';
import {
  Camera,
  CameraOff,
  Ruler,
  Pentagon,
  RotateCcw,
  Download,
  Cpu,
  CheckCircle2,
  AlertCircle,
  Play,
  Layers,
} from 'lucide-react';
import { SolverApiClient } from '../api/client';
import type { SolverResult } from '../types/solver';
import {
  applyHomography,
  computePlanarDistanceMm,
  computePlanarHomography,
  computePlanarPolygonMetrics,
  convertMmToUnits,
  type HomographyResult,
  type Point2D,
} from '../utils/spatialGeometry';
import {
  DEMO_ROOM_PRESET,
  DEMO_SUPPLIERS_PRESET,
  DEMO_TILE_PRESET,
  buildMaterialMilpPayload,
  computeRoomMetrics,
  estimateConcrete,
  estimateFlooringTiles,
  estimatePaint,
  type ConcreteSpec,
  type MaterialSupplier,
  type PaintSpec,
  type RoomDimensions,
  type TileSpec,
} from '../utils/constructionEstimator';
import { detectWebcamARAvailability } from '../utils/xrCapabilities';
import { FloorPlan2D } from './FloorPlan2D';
import { Room3DPreview } from './Room3DPreview';

const { ARController } = ARToolkitPackage;

interface SpatialLabProps {
  apiStatus: 'checking' | 'online' | 'offline';
}

type MeasureTool = 'distance' | 'area';
type MaterialCategory = 'tiles' | 'paint' | 'concrete';
type TrackingState = 'IDLE' | 'CALIBRATION REQUIRED' | 'TRACKING ACTIVE' | 'TRACKING LOST';

export const SpatialLab: React.FC<SpatialLabProps> = ({ apiStatus }) => {
  // Camera & ARToolKit state
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animIdRef = useRef<number | null>(null);
  const arControllerRef = useRef<any>(null);
  const latestHomographyRef = useRef<HomographyResult | null>(null);
  const hadMarkerRef = useRef<boolean>(false);

  const webcamSupported = useMemo(() => detectWebcamARAvailability(), []);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [trackingState, setTrackingState] = useState<TrackingState>('IDLE');
  const [markerSizeMm, setMarkerSizeMm] = useState<number>(100);
  const [reprojErrorPx, setReprojErrorPx] = useState<number | null>(null);

  // Measurement state (stored in calibrated metric mm coordinates)
  const [measureTool, setMeasureTool] = useState<MeasureTool>('distance');
  const [pointsMm, setPointsMm] = useState<Point2D[]>([]);
  const pointsMmRef = useRef<Point2D[]>([]);
  const measureToolRef = useRef<MeasureTool>('distance');

  useEffect(() => {
    pointsMmRef.current = pointsMm;
  }, [pointsMm]);

  useEffect(() => {
    measureToolRef.current = measureTool;
  }, [measureTool]);

  // Room & Material Estimator state (initialized to Demonstration Preset)
  const [room, setRoom] = useState<RoomDimensions>(DEMO_ROOM_PRESET);
  const [materialCategory, setMaterialCategory] = useState<MaterialCategory>('tiles');
  const [tileSpec, setTileSpec] = useState<TileSpec>(DEMO_TILE_PRESET);
  const [paintSpec, setPaintSpec] = useState<PaintSpec>({
    openingDeductionM2: 4.0,
    coverageM2PerLitre: 10.0,
    coats: 2,
    containerSizeLitres: 5.0,
    pricePerContainer: 35.0,
  });
  const [concreteSpec, setConcreteSpec] = useState<ConcreteSpec>({
    slabThicknessMm: 150,
    pricePerM3: 120.0,
  });

  // Suppliers & MILP Optimization state
  const [suppliers, setSuppliers] = useState<MaterialSupplier[]>(DEMO_SUPPLIERS_PRESET);
  const [maxBudget, setMaxBudget] = useState<string>('');
  const [isOptimizing, setIsOptimizing] = useState(false);
  const [milpResult, setMilpResult] = useState<SolverResult | null>(null);
  const [milpError, setMilpError] = useState<string | null>(null);

  // Enumerate cameras when available
  useEffect(() => {
    if (!webcamSupported || !navigator.mediaDevices?.enumerateDevices) return;
    navigator.mediaDevices
      .enumerateDevices()
      .then((list) => setDevices(list.filter((d) => d.kind === 'videoinput')))
      .catch(() => {});
  }, [webcamSupported]);

  const stopCamera = useCallback(() => {
    if (animIdRef.current !== null) {
      cancelAnimationFrame(animIdRef.current);
      animIdRef.current = null;
    }
    if (arControllerRef.current) {
      try {
        arControllerRef.current.dispose();
      } catch {
        // Ignore disposal errors
      }
      arControllerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    latestHomographyRef.current = null;
    hadMarkerRef.current = false;
    setCameraActive(false);
    setTrackingState('IDLE');
    setReprojErrorPx(null);
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  const drawOverlay = useCallback(
    (corners: Point2D[] | null, homography: HomographyResult | null) => {
      const canvas = overlayRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Draw detected 4-corner marker quad
      if (corners && corners.length === 4) {
        ctx.strokeStyle = homography?.valid ? '#34D399' : '#F59E0B';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(corners[0].x, corners[0].y);
        for (let i = 1; i < 4; i++) ctx.lineTo(corners[i].x, corners[i].y);
        ctx.closePath();
        ctx.stroke();

        corners.forEach((c, idx) => {
          ctx.fillStyle = '#E7E8EF';
          ctx.beginPath();
          ctx.arc(c.x, c.y, 4, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#34D399';
          ctx.font = '10px monospace';
          ctx.fillText(`C${idx}`, c.x + 6, c.y - 4);
        });
      }

      // Reproject metric measurement points onto the current video frame
      if (homography?.valid && pointsMmRef.current.length > 0) {
        const imgPts = pointsMmRef.current
          .map((pm) => applyHomography(homography.planeToImage, pm))
          .filter((p): p is Point2D => p !== null);

        if (imgPts.length > 0) {
          ctx.strokeStyle = '#2514ED';
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(imgPts[0].x, imgPts[0].y);
          for (let i = 1; i < imgPts.length; i++) {
            ctx.lineTo(imgPts[i].x, imgPts[i].y);
          }
          if (measureToolRef.current === 'area' && imgPts.length >= 3) {
            ctx.closePath();
            ctx.fillStyle = 'rgba(37, 20, 237, 0.18)';
            ctx.fill();
          }
          ctx.stroke();

          imgPts.forEach((pt, idx) => {
            ctx.fillStyle = '#FFFFFF';
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 5, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = '#2514ED';
            ctx.lineWidth = 2;
            ctx.stroke();
            ctx.fillStyle = '#E7E8EF';
            ctx.font = '11px monospace';
            ctx.fillText(`P${idx + 1}`, pt.x + 7, pt.y - 6);
          });
        }
      }
    },
    []
  );

  const startCamera = async () => {
    setCameraError(null);
    if (!webcamSupported) {
      setCameraError('Webcam API (navigator.mediaDevices.getUserMedia) is unavailable.');
      return;
    }
    stopCamera();

    try {
      const constraints: MediaStreamConstraints = {
        video: selectedDeviceId
          ? { deviceId: { exact: selectedDeviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
          : { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      };
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      streamRef.current = stream;

      const video = videoRef.current;
      if (!video) {
        stopCamera();
        return;
      }
      video.srcObject = stream;
      await video.play();

      const vw = video.videoWidth || 640;
      const vh = video.videoHeight || 480;
      if (overlayRef.current) {
        overlayRef.current.width = vw;
        overlayRef.current.height = vh;
      }

      const arController = await ARController.initWithDimensions(vw, vh, '/ar/camera_para.dat');
      arControllerRef.current = arController;
      const hiroId = await arController.loadMarker('/ar/patt.hiro');

      let frameCorners: Point2D[] | null = null;
      arController.addEventListener('getMarker', (ev: any) => {
        const marker = ev?.data?.marker;
        if (marker && marker.idPatt === hiroId && Array.isArray(marker.vertex) && marker.vertex.length === 4) {
          frameCorners = marker.vertex.map((v: number[]) => ({ x: v[0], y: v[1] }));
        }
      });

      setCameraActive(true);
      setTrackingState('CALIBRATION REQUIRED');

      const tick = () => {
        animIdRef.current = requestAnimationFrame(tick);
        if (video.readyState >= video.HAVE_CURRENT_DATA) {
          frameCorners = null;
          try {
            arController.process(video);
          } catch {
            // Ignore transient frame errors
          }

          if (frameCorners) {
            const hom = computePlanarHomography(frameCorners, markerSizeMm);
            if (hom.valid) {
              hadMarkerRef.current = true;
              latestHomographyRef.current = hom;
              setTrackingState('TRACKING ACTIVE');
              setReprojErrorPx(hom.reprojectionErrorPx);
              drawOverlay(frameCorners, hom);
            } else {
              latestHomographyRef.current = null;
              setTrackingState('CALIBRATION REQUIRED');
              drawOverlay(frameCorners, null);
            }
          } else {
            latestHomographyRef.current = null;
            setTrackingState(hadMarkerRef.current ? 'TRACKING LOST' : 'CALIBRATION REQUIRED');
            drawOverlay(null, null);
          }
        }
      };
      tick();
    } catch (err: any) {
      stopCamera();
      setCameraError(err?.message || 'Camera permission denied or webcam unavailable.');
    }
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = overlayRef.current;
    const hom = latestHomographyRef.current;
    if (!canvas || !hom?.valid) return;

    const rect = canvas.getBoundingClientRect();
    const u = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const v = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const planePt = applyHomography(hom.imageToPlane, { x: u, y: v });
    if (!planePt) return;

    if (measureTool === 'distance') {
      setPointsMm((prev) => (prev.length >= 2 ? [planePt] : [...prev, planePt]));
    } else {
      setPointsMm((prev) => [...prev, planePt]);
    }
  };

  // Derived measurements
  const distanceUnits = useMemo(() => {
    if (measureTool !== 'distance' || pointsMm.length < 2) return null;
    return convertMmToUnits(computePlanarDistanceMm(pointsMm[0], pointsMm[1]));
  }, [measureTool, pointsMm]);

  const polygonMetrics = useMemo(() => {
    if (measureTool !== 'area' || pointsMm.length < 3) return null;
    return computePlanarPolygonMetrics(pointsMm);
  }, [measureTool, pointsMm]);

  // Derived Room & Material Estimates
  const roomMetrics = useMemo(() => computeRoomMetrics(room), [room]);
  const tileEstimate = useMemo(
    () => estimateFlooringTiles(roomMetrics.floorAreaM2, tileSpec),
    [roomMetrics.floorAreaM2, tileSpec]
  );
  const paintEstimate = useMemo(
    () => estimatePaint(roomMetrics.wallAreaM2, paintSpec),
    [roomMetrics.wallAreaM2, paintSpec]
  );
  const concreteEstimate = useMemo(
    () => estimateConcrete(room.lengthM, room.widthM, concreteSpec),
    [room.lengthM, room.widthM, concreteSpec]
  );

  const activeRequiredCoverage = useMemo(() => {
    if (materialCategory === 'tiles') return tileEstimate.requiredCoverageM2;
    if (materialCategory === 'paint') return paintEstimate.requiredLitres;
    return concreteEstimate.volumeM3;
  }, [materialCategory, tileEstimate, paintEstimate, concreteEstimate]);

  const activeCoverageUnit =
    materialCategory === 'tiles' ? 'm²' : materialCategory === 'paint' ? 'L' : 'm³';

  const handleOptimizePurchasing = async () => {
    if (isOptimizing) return;
    setIsOptimizing(true);
    setMilpError(null);
    try {
      const budgetNum = maxBudget.trim() ? Number(maxBudget) : null;
      const payload = buildMaterialMilpPayload(suppliers, activeRequiredCoverage, budgetNum);
      const res = await SolverApiClient.solve(payload);
      setMilpResult(res);
    } catch (err: any) {
      setMilpError(err?.message || 'Solver optimization failed. Verify backend connection.');
    } finally {
      setIsOptimizing(false);
    }
  };

  const milpAllocationSummary = useMemo(() => {
    if (!milpResult?.success || !milpResult.variable_values) return null;
    let totalCoverage = 0;
    const rows = suppliers.map((s, idx) => {
      const pkgs = Math.round(milpResult.variable_values![idx] ?? 0);
      const cov = pkgs * s.packageCoverage;
      totalCoverage += cov;
      return {
        name: s.name,
        packages: pkgs,
        coverage: cov,
        cost: pkgs * s.pricePerPackage,
      };
    });
    return {
      rows,
      totalCoverage,
      excess: Math.max(0, totalCoverage - activeRequiredCoverage),
    };
  }, [milpResult, suppliers, activeRequiredCoverage]);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6 font-sans">
      {/* Header & Operational Status Indicators */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-graphite-border pb-5">
        <div>
          <div className="flex items-center gap-2 text-[11px] font-mono text-ash uppercase tracking-widest mb-1">
            <Ruler className="w-3.5 h-3.5 text-electric" />
            <span>VØRTEX Spatial · Planar AR Measurement &amp; Construction MILP</span>
          </div>
          <h1 className="text-2xl font-display font-bold text-silver tracking-tight">
            SPATIAL LAB — AR Measurement &amp; Material Optimization
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] uppercase tracking-wider">
          <span
            className={`px-2 py-1 border ${
              cameraActive
                ? 'bg-emerald-950/60 border-emerald-700 text-emerald-300'
                : 'border-steel/40 text-ash'
            }`}
          >
            {cameraActive ? 'CAMERA ACTIVE' : webcamSupported ? 'CAMERA READY' : 'CAMERA UNAVAILABLE'}
          </span>

          <span
            className={`px-2 py-1 border ${
              trackingState === 'TRACKING ACTIVE'
                ? 'bg-electric/25 border-electric text-chrome'
                : trackingState === 'TRACKING LOST'
                ? 'bg-rose-950/50 border-rose-700 text-rose-300'
                : 'bg-amber-950/40 border-amber-800 text-amber-300'
            }`}
          >
            {trackingState === 'IDLE' ? 'CALIBRATION REQUIRED' : trackingState}
          </span>

          {(distanceUnits || polygonMetrics) && (
            <span className="px-2 py-1 border border-electric/60 text-chrome">
              MEASUREMENT ESTIMATE
            </span>
          )}

          <span
            className={`px-2 py-1 border ${
              apiStatus === 'online'
                ? 'bg-emerald-950/60 border-emerald-700 text-emerald-300'
                : 'border-rose-800 text-rose-300'
            }`}
          >
            {apiStatus === 'online' ? 'SOLVER CONNECTED' : 'SOLVER OFFLINE'}
          </span>

          {milpResult?.status === 'OPTIMAL' && (
            <span className="px-2 py-1 bg-emerald-950/60 border border-emerald-700 text-emerald-300">
              OPTIMAL PLAN GENERATED
            </span>
          )}
        </div>
      </div>

      {/* Split-Screen Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* LEFT WORKSPACE: Webcam AR, Calibration & Planar Measurement */}
        <div className="xl:col-span-7 space-y-4">
          <div className="p-4 bg-obsidian-surface border border-graphite-border rounded-sm space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                {!cameraActive ? (
                  <button
                    onClick={startCamera}
                    disabled={!webcamSupported}
                    className="px-3.5 py-2 bg-electric hover:bg-electric-glow disabled:opacity-40 text-white font-mono text-xs uppercase rounded-sm flex items-center gap-1.5"
                  >
                    <Camera className="w-3.5 h-3.5" />
                    <span>Start Camera</span>
                  </button>
                ) : (
                  <button
                    onClick={stopCamera}
                    className="px-3.5 py-2 bg-rose-700 hover:bg-rose-600 text-white font-mono text-xs uppercase rounded-sm flex items-center gap-1.5"
                  >
                    <CameraOff className="w-3.5 h-3.5" />
                    <span>Stop Camera</span>
                  </button>
                )}

                <button
                  onClick={() => setPointsMm([])}
                  className="px-3 py-2 border border-graphite-border hover:border-steel text-ash hover:text-chrome font-mono text-xs uppercase rounded-sm flex items-center gap-1.5"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>Reset Points</span>
                </button>
              </div>

              <div className="flex items-center gap-2 font-mono text-xs">
                <button
                  onClick={() => {
                    setMeasureTool('distance');
                    setPointsMm([]);
                  }}
                  className={`px-2.5 py-1.5 border rounded-sm flex items-center gap-1 ${
                    measureTool === 'distance'
                      ? 'bg-graphite border-electric text-chrome'
                      : 'border-graphite-border text-ash'
                  }`}
                >
                  <Ruler className="w-3.5 h-3.5" />
                  <span>Distance</span>
                </button>
                <button
                  onClick={() => {
                    setMeasureTool('area');
                    setPointsMm([]);
                  }}
                  className={`px-2.5 py-1.5 border rounded-sm flex items-center gap-1 ${
                    measureTool === 'area'
                      ? 'bg-graphite border-electric text-chrome'
                      : 'border-graphite-border text-ash'
                  }`}
                >
                  <Pentagon className="w-3.5 h-3.5" />
                  <span>Area</span>
                </button>
              </div>
            </div>

            {/* Calibration Inputs & Camera Selector */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1 font-mono text-xs">
              <div>
                <label className="text-[10px] text-violet-muted uppercase block mb-1">
                  Hiro Marker Size (mm)
                </label>
                <input
                  type="number"
                  min={10}
                  max={2000}
                  value={markerSizeMm}
                  onChange={(e) => setMarkerSizeMm(Math.max(10, Number(e.target.value) || 100))}
                  className="w-full px-2.5 py-1.5 bg-obsidian border border-graphite-border text-chrome rounded-sm"
                />
              </div>

              <div>
                <label className="text-[10px] text-violet-muted uppercase block mb-1">
                  Camera Source
                </label>
                <select
                  value={selectedDeviceId}
                  onChange={(e) => setSelectedDeviceId(e.target.value)}
                  className="w-full px-2.5 py-1.5 bg-obsidian border border-graphite-border text-chrome rounded-sm"
                >
                  <option value="">Default Webcam</option>
                  {devices.map((d, i) => (
                    <option key={d.deviceId || i} value={d.deviceId}>
                      {d.label || `Camera ${i + 1}`}
                    </option>
                  ))}
                </select>
              </div>

              <div className="flex items-end">
                <a
                  href="/ar/hiro.png"
                  download="vortex-hiro-marker.png"
                  className="w-full px-2.5 py-1.5 bg-graphite hover:bg-graphite-light border border-graphite-border text-chrome rounded-sm flex items-center justify-center gap-1.5 uppercase text-[11px]"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Hiro Marker</span>
                </a>
              </div>
            </div>

            {cameraError && (
              <div className="p-2.5 bg-rose-950/30 border border-rose-800 rounded-sm text-xs font-mono text-rose-200 flex items-center gap-2">
                <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
                <span>{cameraError}</span>
              </div>
            )}

            {/* Video + Calibration Overlay Canvas */}
            <div className="relative h-[380px] bg-obsidian border border-graphite-border rounded-sm overflow-hidden flex items-center justify-center">
              <video
                ref={videoRef}
                playsInline
                muted
                className={`w-full h-full object-contain ${cameraActive ? 'block' : 'hidden'}`}
              />
              <canvas
                ref={overlayRef}
                onClick={handleCanvasClick}
                className={`absolute inset-0 w-full h-full object-contain ${
                  cameraActive ? 'cursor-crosshair' : 'pointer-events-none'
                }`}
              />
              {!cameraActive && (
                <div className="text-center p-6 font-mono text-xs space-y-2 max-w-md">
                  <Camera className="w-7 h-7 text-violet-muted mx-auto" />
                  <span className="text-chrome font-semibold uppercase block">
                    Planar AR Calibration Standby
                  </span>
                  <p className="text-violet-muted leading-relaxed">
                    Place the printed Hiro marker flat on the target floor or wall plane, enter its
                    exact physical width in mm, click <strong>Start Camera</strong>, then click
                    points on the calibrated plane to measure.
                  </p>
                </div>
              )}
            </div>

            {/* Live Planar Measurement Readout */}
            <div className="p-3 bg-obsidian border border-graphite-border rounded-sm font-mono text-xs flex flex-wrap items-center justify-between gap-3">
              {distanceUnits ? (
                <>
                  <div>
                    <span className="text-[10px] text-violet-muted uppercase block">
                      Planar Distance Estimate
                    </span>
                    <span className="text-chrome font-bold text-sm">
                      {distanceUnits.m.toFixed(3)} m · {distanceUnits.cm.toFixed(1)} cm ·{' '}
                      {distanceUnits.mm.toFixed(0)} mm · {distanceUnits.ft.toFixed(2)} ft
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={() =>
                        setRoom((r) => ({
                          ...r,
                          lengthM: Number(distanceUnits.m.toFixed(3)),
                          lengthSource: 'CAMERA',
                        }))
                      }
                      className="px-2.5 py-1 bg-electric/20 border border-electric text-chrome rounded-sm text-[11px]"
                    >
                      Set as Length
                    </button>
                    <button
                      onClick={() =>
                        setRoom((r) => ({
                          ...r,
                          widthM: Number(distanceUnits.m.toFixed(3)),
                          widthSource: 'CAMERA',
                        }))
                      }
                      className="px-2.5 py-1 bg-electric/20 border border-electric text-chrome rounded-sm text-[11px]"
                    >
                      Set as Width
                    </button>
                  </div>
                </>
              ) : polygonMetrics ? (
                <div>
                  <span className="text-[10px] text-violet-muted uppercase block">
                    Polygon Area &amp; Perimeter Estimate ({pointsMm.length} vertices)
                  </span>
                  <span className="text-chrome font-bold text-sm">
                    Area: {polygonMetrics.areaM2.toFixed(3)} m² ({polygonMetrics.areaFt2.toFixed(2)} ft²)
                    {' · '}Perimeter: {polygonMetrics.perimeterM.toFixed(3)} m
                  </span>
                </div>
              ) : (
                <span className="text-violet-muted text-[11px]">
                  {trackingState === 'TRACKING ACTIVE'
                    ? `Reference detected (reproj err: ${reprojErrorPx?.toFixed(2) ?? '0.00'} px). Click ${
                        measureTool === 'distance' ? '2 points' : '3+ points'
                      } on the same plane.`
                    : 'Waiting for calibrated Hiro marker detection on target plane (all frame processing is local).'}
                </span>
              )}
            </div>
          </div>
        </div>

        {/* RIGHT WORKSPACE: Room Dimensions, Material Estimator & MILP Optimizer */}
        <div className="xl:col-span-5 space-y-4">
          <div className="p-4 bg-obsidian-surface border border-graphite-border rounded-sm space-y-4 font-mono text-xs">
            <div className="flex items-center justify-between border-b border-graphite-border pb-2.5">
              <span className="font-semibold text-chrome uppercase tracking-wider text-[11px]">
                Room Dimensions &amp; Material Estimator
              </span>
              <button
                onClick={() => {
                  setRoom(DEMO_ROOM_PRESET);
                  setTileSpec(DEMO_TILE_PRESET);
                  setSuppliers(DEMO_SUPPLIERS_PRESET);
                  setMaterialCategory('tiles');
                }}
                className="px-2.5 py-1 bg-graphite hover:bg-graphite-light border border-graphite-border text-chrome rounded-sm text-[10px] uppercase"
              >
                Load Demo Preset (5×4×3m)
              </button>
            </div>

            {/* Room Inputs */}
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label className="text-[10px] text-violet-muted block mb-1">
                  Length (m) · <span className="text-electric">{room.lengthSource}</span>
                </label>
                <input
                  type="number"
                  step="0.1"
                  min={0.1}
                  value={room.lengthM}
                  onChange={(e) =>
                    setRoom((r) => ({
                      ...r,
                      lengthM: Math.max(0.1, Number(e.target.value) || 0),
                      lengthSource: 'MANUAL',
                    }))
                  }
                  className="w-full px-2 py-1.5 bg-obsidian border border-graphite-border text-chrome rounded-sm"
                />
              </div>
              <div>
                <label className="text-[10px] text-violet-muted block mb-1">
                  Width (m) · <span className="text-electric">{room.widthSource}</span>
                </label>
                <input
                  type="number"
                  step="0.1"
                  min={0.1}
                  value={room.widthM}
                  onChange={(e) =>
                    setRoom((r) => ({
                      ...r,
                      widthM: Math.max(0.1, Number(e.target.value) || 0),
                      widthSource: 'MANUAL',
                    }))
                  }
                  className="w-full px-2 py-1.5 bg-obsidian border border-graphite-border text-chrome rounded-sm"
                />
              </div>
              <div>
                <label className="text-[10px] text-violet-muted block mb-1">
                  Height (m) · <span className="text-ash">MANUAL</span>
                </label>
                <input
                  type="number"
                  step="0.1"
                  min={0.1}
                  value={room.heightM}
                  onChange={(e) =>
                    setRoom((r) => ({
                      ...r,
                      heightM: Math.max(0.1, Number(e.target.value) || 0),
                      heightSource: 'MANUAL',
                    }))
                  }
                  className="w-full px-2 py-1.5 bg-obsidian border border-graphite-border text-chrome rounded-sm"
                />
              </div>
            </div>

            {/* Material Tabs */}
            <div className="flex border border-graphite-border rounded-sm overflow-hidden">
              {(['tiles', 'paint', 'concrete'] as MaterialCategory[]).map((cat) => (
                <button
                  key={cat}
                  onClick={() => {
                    setMaterialCategory(cat);
                    setMilpResult(null);
                  }}
                  className={`flex-1 py-1.5 uppercase text-[11px] transition-colors ${
                    materialCategory === cat
                      ? 'bg-electric text-white font-semibold'
                      : 'bg-obsidian text-ash hover:text-chrome'
                  }`}
                >
                  {cat === 'tiles' ? 'Flooring & Tiles' : cat}
                </button>
              ))}
            </div>

            {/* Category-Specific Inputs & Estimate */}
            {materialCategory === 'tiles' && (
              <div className="space-y-2 p-3 bg-obsidian border border-graphite-border rounded-sm">
                <div className="grid grid-cols-3 gap-2">
                  <div>
                    <label className="text-[10px] text-violet-muted block">Tile W (mm)</label>
                    <input
                      type="number"
                      value={tileSpec.tileWidthMm}
                      onChange={(e) =>
                        setTileSpec((s) => ({ ...s, tileWidthMm: Number(e.target.value) || 600 }))
                      }
                      className="w-full px-2 py-1 bg-obsidian-surface border border-graphite-border text-chrome rounded-sm"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-violet-muted block">Tile L (mm)</label>
                    <input
                      type="number"
                      value={tileSpec.tileLengthMm}
                      onChange={(e) =>
                        setTileSpec((s) => ({ ...s, tileLengthMm: Number(e.target.value) || 600 }))
                      }
                      className="w-full px-2 py-1 bg-obsidian-surface border border-graphite-border text-chrome rounded-sm"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-violet-muted block">Wastage (%)</label>
                    <input
                      type="number"
                      value={tileSpec.wastagePercent}
                      onChange={(e) =>
                        setTileSpec((s) => ({ ...s, wastagePercent: Number(e.target.value) || 0 }))
                      }
                      className="w-full px-2 py-1 bg-obsidian-surface border border-graphite-border text-chrome rounded-sm"
                    />
                  </div>
                </div>
                <div className="text-[11px] text-chrome pt-1 flex justify-between">
                  <span>
                    Est. Tiles: <strong>{tileEstimate.estimatedTiles}</strong> (Coverage:{' '}
                    <strong>{tileEstimate.requiredCoverageM2.toFixed(2)} m²</strong>)
                  </span>
                  <span className="text-violet-muted">Area-based preliminary estimate</span>
                </div>
              </div>
            )}

            {materialCategory === 'paint' && (
              <div className="space-y-2 p-3 bg-obsidian border border-graphite-border rounded-sm">
                <div className="grid grid-cols-3 gap-2">
                  <div>
                    <label className="text-[10px] text-violet-muted block">Openings (m²)</label>
                    <input
                      type="number"
                      value={paintSpec.openingDeductionM2}
                      onChange={(e) =>
                        setPaintSpec((s) => ({
                          ...s,
                          openingDeductionM2: Number(e.target.value) || 0,
                        }))
                      }
                      className="w-full px-2 py-1 bg-obsidian-surface border border-graphite-border text-chrome rounded-sm"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-violet-muted block">Cov (m²/L)</label>
                    <input
                      type="number"
                      value={paintSpec.coverageM2PerLitre}
                      onChange={(e) =>
                        setPaintSpec((s) => ({
                          ...s,
                          coverageM2PerLitre: Number(e.target.value) || 10,
                        }))
                      }
                      className="w-full px-2 py-1 bg-obsidian-surface border border-graphite-border text-chrome rounded-sm"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-violet-muted block">Coats</label>
                    <input
                      type="number"
                      value={paintSpec.coats}
                      onChange={(e) =>
                        setPaintSpec((s) => ({ ...s, coats: Number(e.target.value) || 1 }))
                      }
                      className="w-full px-2 py-1 bg-obsidian-surface border border-graphite-border text-chrome rounded-sm"
                    />
                  </div>
                </div>
                <div className="text-[11px] text-chrome pt-1 flex justify-between">
                  <span>
                    Net Wall: <strong>{paintEstimate.netWallAreaM2.toFixed(2)} m²</strong>
                  </span>
                  <span>
                    Required: <strong>{paintEstimate.requiredLitres.toFixed(2)} L</strong>
                  </span>
                </div>
              </div>
            )}

            {materialCategory === 'concrete' && (
              <div className="space-y-2 p-3 bg-obsidian border border-graphite-border rounded-sm">
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="text-[10px] text-violet-muted block">
                      Slab Thickness (mm, Manual)
                    </label>
                    <input
                      type="number"
                      value={concreteSpec.slabThicknessMm}
                      onChange={(e) =>
                        setConcreteSpec((s) => ({
                          ...s,
                          slabThicknessMm: Number(e.target.value) || 100,
                        }))
                      }
                      className="w-full px-2 py-1 bg-obsidian-surface border border-graphite-border text-chrome rounded-sm"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-violet-muted block">Price / m³</label>
                    <input
                      type="number"
                      value={concreteSpec.pricePerM3}
                      onChange={(e) =>
                        setConcreteSpec((s) => ({ ...s, pricePerM3: Number(e.target.value) || 0 }))
                      }
                      className="w-full px-2 py-1 bg-obsidian-surface border border-graphite-border text-chrome rounded-sm"
                    />
                  </div>
                </div>
                <div className="text-[11px] text-chrome pt-1 flex justify-between">
                  <span>
                    Volume: <strong>{concreteEstimate.volumeM3.toFixed(3)} m³</strong>
                  </span>
                  <span>
                    Est. Cost: <strong>${concreteEstimate.estimatedCost.toFixed(2)}</strong>
                  </span>
                </div>
              </div>
            )}

            {/* Supplier MILP Optimization Table */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold text-chrome uppercase">
                  Supplier MILP Purchasing ({activeRequiredCoverage.toFixed(2)} {activeCoverageUnit})
                </span>
                <input
                  type="number"
                  placeholder="Max Budget (opt)"
                  value={maxBudget}
                  onChange={(e) => setMaxBudget(e.target.value)}
                  className="w-32 px-2 py-1 bg-obsidian border border-graphite-border text-chrome rounded-sm text-[11px]"
                />
              </div>

              <div className="space-y-1.5 max-h-40 overflow-y-auto">
                {suppliers.map((sup, idx) => (
                  <div
                    key={sup.id}
                    className="grid grid-cols-12 gap-1.5 items-center bg-obsidian border border-graphite-border p-1.5 rounded-sm text-[11px]"
                  >
                    <span className="col-span-5 text-chrome truncate">{sup.name}</span>
                    <input
                      type="number"
                      step="0.5"
                      title={`Package size (${activeCoverageUnit})`}
                      value={sup.packageCoverage}
                      onChange={(e) => {
                        const val = Number(e.target.value) || 1;
                        setSuppliers((prev) =>
                          prev.map((item, i) => (i === idx ? { ...item, packageCoverage: val } : item))
                        );
                      }}
                      className="col-span-2 px-1.5 py-0.5 bg-obsidian-surface border border-graphite-border text-chrome"
                    />
                    <input
                      type="number"
                      title="Price per package"
                      value={sup.pricePerPackage}
                      onChange={(e) => {
                        const val = Number(e.target.value) || 0;
                        setSuppliers((prev) =>
                          prev.map((item, i) => (i === idx ? { ...item, pricePerPackage: val } : item))
                        );
                      }}
                      className="col-span-3 px-1.5 py-0.5 bg-obsidian-surface border border-graphite-border text-chrome"
                    />
                    <input
                      type="number"
                      title="Max stock"
                      value={sup.maxStockPackages}
                      onChange={(e) => {
                        const val = Number(e.target.value) || 0;
                        setSuppliers((prev) =>
                          prev.map((item, i) => (i === idx ? { ...item, maxStockPackages: val } : item))
                        );
                      }}
                      className="col-span-2 px-1.5 py-0.5 bg-obsidian-surface border border-graphite-border text-chrome"
                    />
                  </div>
                ))}
              </div>

              <button
                onClick={handleOptimizePurchasing}
                disabled={isOptimizing || apiStatus !== 'online'}
                className="w-full py-2.5 bg-electric hover:bg-electric-glow disabled:opacity-40 disabled:cursor-not-allowed text-white font-semibold uppercase tracking-wider rounded-sm flex items-center justify-center gap-2 transition-colors"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>
                  {isOptimizing
                    ? 'Running VORTEX MILP Solver...'
                    : apiStatus === 'online'
                    ? 'Optimize Purchasing (MILP)'
                    : 'Connect Local or Remote Solver to Optimize'}
                </span>
              </button>

              {milpError && (
                <div className="p-2 bg-rose-950/30 border border-rose-800 text-rose-200 rounded-sm text-[11px]">
                  {milpError}
                </div>
              )}

              {milpResult && (
                <div className="p-3 bg-obsidian border border-graphite-border rounded-sm space-y-2 text-[11px]">
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-1.5 font-semibold text-emerald-300">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      Status: {milpResult.status}
                    </span>
                    <span className="text-chrome font-bold">
                      Total Cost: ${Number(milpResult.objective_value ?? 0).toFixed(2)}
                    </span>
                  </div>

                  <div className="flex flex-wrap justify-between text-violet-muted border-b border-graphite-border pb-1.5">
                    <span className="flex items-center gap-1">
                      <Cpu className="w-3 h-3 text-electric" />
                      Backend: {milpResult.device_diagnostics?.executed_backend ?? 'CPU'}
                    </span>
                    <span>Time: {Number(milpResult.wall_time_ms ?? 0).toFixed(3)} ms</span>
                  </div>

                  {milpAllocationSummary && (
                    <div className="space-y-1">
                      {milpAllocationSummary.rows.map((r) => (
                        <div key={r.name} className="flex justify-between text-chrome">
                          <span>{r.name}</span>
                          <span>
                            {r.packages} pkgs ({r.coverage.toFixed(2)} {activeCoverageUnit}) · $
                            {r.cost.toFixed(2)}
                          </span>
                        </div>
                      ))}
                      <div className="pt-1 border-t border-graphite-border flex justify-between text-violet-muted">
                        <span>
                          Total Coverage: {milpAllocationSummary.totalCoverage.toFixed(2)}{' '}
                          {activeCoverageUnit}
                        </span>
                        <span>
                          Excess: {milpAllocationSummary.excess.toFixed(2)} {activeCoverageUnit}
                        </span>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* BOTTOM WORKSPACE: 2D Floor Plan, 3D Room Representation & Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <FloorPlan2D
          room={room}
          tileSpec={tileSpec}
          showTileGrid={materialCategory === 'tiles'}
        />
        <Room3DPreview room={room} />
        <div className="bg-obsidian border border-graphite-border rounded-sm p-4 font-mono text-xs flex flex-col justify-between space-y-3">
          <div className="space-y-2">
            <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-chrome font-semibold">
              <Layers className="w-3.5 h-3.5 text-electric" />
              <span>Preliminary Material Summary</span>
            </div>
            <div className="space-y-1.5 text-[11px]">
              <div className="flex justify-between">
                <span className="text-violet-muted">Floor Area</span>
                <span className="text-chrome font-semibold">{roomMetrics.floorAreaM2.toFixed(2)} m²</span>
              </div>
              <div className="flex justify-between">
                <span className="text-violet-muted">Gross Wall Area</span>
                <span className="text-chrome font-semibold">{roomMetrics.wallAreaM2.toFixed(2)} m²</span>
              </div>
              <div className="flex justify-between">
                <span className="text-violet-muted">Estimated Volume</span>
                <span className="text-chrome font-semibold">{roomMetrics.volumeM3.toFixed(2)} m³</span>
              </div>
              <div className="flex justify-between pt-1 border-t border-graphite-border">
                <span className="text-violet-muted">Flooring Coverage ({tileSpec.wastagePercent}% waste)</span>
                <span className="text-chrome">{tileEstimate.requiredCoverageM2.toFixed(2)} m²</span>
              </div>
              <div className="flex justify-between">
                <span className="text-violet-muted">Paint Requirement</span>
                <span className="text-chrome">{paintEstimate.requiredLitres.toFixed(2)} L</span>
              </div>
              <div className="flex justify-between">
                <span className="text-violet-muted">Concrete Slab Volume</span>
                <span className="text-chrome">{concreteEstimate.volumeM3.toFixed(3)} m³</span>
              </div>
            </div>
          </div>

          <p className="text-[10px] text-amber-300/80 border-t border-graphite-border pt-2 leading-relaxed">
            Preliminary estimates only. All planar camera measurements and material quantities
            require physical tape-measure verification prior to procurement.
          </p>
        </div>
      </div>
    </div>
  );
};

export default SpatialLab;
