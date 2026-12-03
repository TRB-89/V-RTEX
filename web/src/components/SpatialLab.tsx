import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import ARToolkitPackage from '@ar-js-org/artoolkit5-js';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import {
  Camera,
  CameraOff,
  Ruler,
  Pentagon,
  Square,
  Home,
  Check,
  Download,
  Cpu,
  CheckCircle2,
  AlertCircle,
  Play,
  Layers,
  Hand,
  Eye,
  FlipHorizontal2,
  Maximize2,
  Minimize2,
  Bug,
} from 'lucide-react';
import { SolverApiClient } from '../api/client';
import type { SolverResult } from '../types/solver';
import {
  analyzeImagePolygon,
  analyzePolygonMm,
  applyHomography,
  clientPointToVideoImageCoords,
  computePlanarDistanceMm,
  computePlanarHomography,
  computeRectangularHomography,
  convertMmToUnits,
  normalizedLandmarkToImageCoords,
  type HomographyResult,
  type Point2D,
} from '../utils/spatialGeometry';
import {
  DualHandTracker,
  HAND_CONNECTIONS,
  type DualHandFrameResult,
  type DualHandStatus,
  type HandLandmark,
  type HandSide,
} from '../utils/handGestures';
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

type MeasureMode = 'distance' | 'four_point_area' | 'polygon' | 'room';
type CaptureSource = 'Left' | 'Right' | 'Click';

interface CapturedMeasurementPoint {
  id: number;
  imgPt: Point2D;
  planeMm: Point2D | null;
  source: CaptureSource;
  capturedAtMs: number;
}
type CalibrationMode = 'hiro' | 'manual_rect';
type MaterialCategory = 'tiles' | 'paint' | 'concrete';
type DisplayUnit = 'm' | 'cm' | 'mm' | 'ft';
type TrackingState = 'IDLE' | 'CALIBRATION REQUIRED' | 'TRACKING ACTIVE' | 'TRACKING LOST';

interface ConfirmedMeasurement {
  id: string;
  mode: MeasureMode;
  label: string;
  lengthM?: number;
  widthM?: number;
  areaM2?: number;
  perimeterM?: number;
  isIrregularPolygon?: boolean;
  timestamp: string;
}

function formatLength(mm: number, unit: DisplayUnit): string {
  if (unit === 'mm') return `${mm.toFixed(0)} mm`;
  if (unit === 'cm') return `${(mm / 10).toFixed(1)} cm`;
  if (unit === 'ft') return `${(mm / 304.8).toFixed(2)} ft`;
  return `${(mm / 1000).toFixed(3)} m`;
}

function formatArea(areaM2: number, unit: DisplayUnit): string {
  if (unit === 'mm') return `${(areaM2 * 1_000_000).toFixed(0)} mm²`;
  if (unit === 'cm') return `${(areaM2 * 10_000).toFixed(1)} cm²`;
  if (unit === 'ft') return `${(areaM2 * 10.7639104167).toFixed(2)} ft²`;
  return `${areaM2.toFixed(3)} m²`;
}

export const SpatialLab: React.FC<SpatialLabProps> = ({ apiStatus }) => {
  // DOM & Vision refs
  const fullscreenHostRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animIdRef = useRef<number | null>(null);
  const arControllerRef = useRef<any>(null);
  const handLandmarkerRef = useRef<HandLandmarker | null>(null);
  const latestHomographyRef = useRef<HomographyResult | null>(null);
  const hadMarkerRef = useRef<boolean>(false);
  const dualTrackerRef = useRef(
    new DualHandTracker({
      pinchCooldownMs: 500,
      confirmHoldMs: 500,
      resetHoldMs: 900,
      postPinchSuppressMs: 600,
      missingGraceMs: 150,
    })
  );
  const pulseUntilRef = useRef<number>(0);
  const nextPointIdRef = useRef<number>(1);

  const webcamSupported = useMemo(() => detectWebcamARAvailability(), []);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [isFullscreenAR, setIsFullscreenAR] = useState(false);

  // Calibration state
  const [calibrationMode, setCalibrationMode] = useState<CalibrationMode>('hiro');
  const [markerSizeMm, setMarkerSizeMm] = useState<number>(100);
  const [rectRefWidthMm, setRectRefWidthMm] = useState<number>(210);
  const [rectRefHeightMm, setRectRefHeightMm] = useState<number>(297);
  const [manualCornersPx, setManualCornersPx] = useState<Point2D[]>([]);
  const [trackingState, setTrackingState] = useState<TrackingState>('IDLE');
  const [reprojErrorPx, setReprojErrorPx] = useState<number | null>(null);

  // Dual-Hand Tracking & Gesture Toggles
  const [handTrackingEnabled, setHandTrackingEnabled] = useState<boolean>(true);
  const [gestureControlEnabled, setGestureControlEnabled] = useState<boolean>(true);
  const [showSkeleton, setShowSkeleton] = useState<boolean>(true);
  const [mirrorVideo, setMirrorVideo] = useState<boolean>(true);
  const [dualHandStatus, setDualHandStatus] = useState<DualHandStatus>('NO HANDS DETECTED');
  const [leftInfo, setLeftInfo] = useState<{ detected: boolean; gesture: string; conf: number }>({
    detected: false,
    gesture: 'NONE',
    conf: 0,
  });
  const [rightInfo, setRightInfo] = useState<{ detected: boolean; gesture: string; conf: number }>({
    detected: false,
    gesture: 'NONE',
    conf: 0,
  });
  const [handDelegate, setHandDelegate] = useState<string>('NONE');
  const [showDebugHud, setShowDebugHud] = useState<boolean>(false);
  const [debugInfo, setDebugInfo] = useState<{
    detectedHands: number;
    leftGesture: string;
    rightGesture: string;
    leftPinchEvent: string;
    rightPinchEvent: string;
    leftTip: string;
    rightTip: string;
    lastCaptureEvent: string;
    rejectedReason: string | null;
    calibrationValid: boolean;
  }>({
    detectedHands: 0,
    leftGesture: 'NONE',
    rightGesture: 'NONE',
    leftPinchEvent: 'NONE',
    rightPinchEvent: 'NONE',
    leftTip: '—',
    rightTip: '—',
    lastCaptureEvent: 'None',
    rejectedReason: null,
    calibrationValid: false,
  });

  // Refs for animation loop
  const handEnabledRef = useRef(handTrackingEnabled);
  const gestureEnabledRef = useRef(gestureControlEnabled);
  const showSkeletonRef = useRef(showSkeleton);
  const mirrorRef = useRef(mirrorVideo);
  const calibModeRef = useRef(calibrationMode);
  const manualCornersRef = useRef<Point2D[]>([]);

  useEffect(() => { handEnabledRef.current = handTrackingEnabled; }, [handTrackingEnabled]);
  useEffect(() => { gestureEnabledRef.current = gestureControlEnabled; }, [gestureControlEnabled]);
  useEffect(() => { showSkeletonRef.current = showSkeleton; }, [showSkeleton]);
  useEffect(() => { mirrorRef.current = mirrorVideo; }, [mirrorVideo]);
  useEffect(() => { calibModeRef.current = calibrationMode; }, [calibrationMode]);
  useEffect(() => { manualCornersRef.current = manualCornersPx; }, [manualCornersPx]);

  // Measurement State
  const [measureMode, setMeasureMode] = useState<MeasureMode>('four_point_area');
  const [displayUnit, setDisplayUnit] = useState<DisplayUnit>('m');
  const [capturedPoints, setCapturedPoints] = useState<CapturedMeasurementPoint[]>([]);
  const [frozen, setFrozen] = useState<boolean>(false);
  const [history, setHistory] = useState<ConfirmedMeasurement[]>([]);
  const [overrideFloorAreaM2, setOverrideFloorAreaM2] = useState<number | null>(null);

  const capturedPointsRef = useRef<CapturedMeasurementPoint[]>([]);
  const measureModeRef = useRef<MeasureMode>('four_point_area');
  const displayUnitRef = useRef<DisplayUnit>('m');
  const frozenRef = useRef<boolean>(false);

  useEffect(() => { capturedPointsRef.current = capturedPoints; }, [capturedPoints]);
  useEffect(() => { measureModeRef.current = measureMode; }, [measureMode]);
  useEffect(() => { displayUnitRef.current = displayUnit; }, [displayUnit]);
  useEffect(() => { frozenRef.current = frozen; }, [frozen]);

  // Room & Material Estimator state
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
  const [suppliers, setSuppliers] = useState<MaterialSupplier[]>(DEMO_SUPPLIERS_PRESET);
  const [maxBudget, setMaxBudget] = useState<string>('');
  const [isOptimizing, setIsOptimizing] = useState(false);
  const [milpResult, setMilpResult] = useState<SolverResult | null>(null);
  const [milpError, setMilpError] = useState<string | null>(null);

  useEffect(() => {
    if (!webcamSupported || !navigator.mediaDevices?.enumerateDevices) return;
    navigator.mediaDevices
      .enumerateDevices()
      .then((list) => setDevices(list.filter((d) => d.kind === 'videoinput')))
      .catch(() => {});
  }, [webcamSupported]);

  // Fullscreen & Escape key management (prevents page scrolling while in fullscreen AR)
  useEffect(() => {
    if (isFullscreenAR) {
      document.body.style.overflow = 'hidden';
    } else {
      document.body.style.overflow = '';
    }

    const onFsChange = () => {
      if (!document.fullscreenElement && isFullscreenAR) {
        // Native fullscreen exited via browser Escape
        setIsFullscreenAR(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isFullscreenAR) {
        setIsFullscreenAR(false);
        if (document.fullscreenElement) {
          document.exitFullscreen().catch(() => {});
        }
      }
    };

    document.addEventListener('fullscreenchange', onFsChange);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = '';
      document.removeEventListener('fullscreenchange', onFsChange);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [isFullscreenAR]);

  const enterFullscreenAR = async () => {
    setIsFullscreenAR(true);
    const host = fullscreenHostRef.current;
    if (host && typeof host.requestFullscreen === 'function') {
      try {
        await host.requestFullscreen();
      } catch {
        // Seamless full-viewport fixed fallback remains active
      }
    }
  };

  const exitFullscreenAR = async () => {
    setIsFullscreenAR(false);
    if (document.fullscreenElement) {
      try {
        await document.exitFullscreen();
      } catch {
        // Ignore
      }
    }
  };

  // Derived measurements
  const isCalibratedMeasurement = useMemo(() => {
    return capturedPoints.length > 0 && capturedPoints.every((p) => p.planeMm !== null);
  }, [capturedPoints]);

  const pointsMm = useMemo(() => {
    if (!isCalibratedMeasurement) return [] as Point2D[];
    return capturedPoints.map((p) => p.planeMm as Point2D);
  }, [capturedPoints, isCalibratedMeasurement]);

  const distanceUnits = useMemo(() => {
    if ((measureMode !== 'distance' && measureMode !== 'room') || pointsMm.length < 2) return null;
    return convertMmToUnits(computePlanarDistanceMm(pointsMm[0], pointsMm[1]));
  }, [measureMode, pointsMm]);

  const imagePolygonAnalysis = useMemo(() => {
    if ((measureMode !== 'four_point_area' && measureMode !== 'polygon') || capturedPoints.length < 3) {
      return null;
    }
    return analyzeImagePolygon(capturedPoints.map((p) => p.imgPt));
  }, [measureMode, capturedPoints]);

  const polygonAnalysis = useMemo(() => {
    if ((measureMode !== 'four_point_area' && measureMode !== 'polygon') || pointsMm.length < 3) {
      return null;
    }
    return analyzePolygonMm(pointsMm);
  }, [measureMode, pointsMm]);

  const fourPointProgressLabel = useMemo(() => {
    if (measureMode !== 'four_point_area') return null;
    if (capturedPoints.length === 0) return '0/4 — Place first point';
    if (capturedPoints.length === 1) return '1/4 — Place second point';
    if (capturedPoints.length === 2) return '2/4 — Place third point';
    if (capturedPoints.length === 3) return '3/4 — Place final point';
    if (polygonAnalysis?.valid) return '4/4 — Area captured';
    if (polygonAnalysis && !polygonAnalysis.valid) return `4/4 — ${polygonAnalysis.reason || 'Invalid polygon'}`;
    if (imagePolygonAnalysis?.valid) return '4/4 — Visual polygon captured';
    return `4/4 — ${imagePolygonAnalysis?.reason || 'Invalid polygon'}`;
  }, [measureMode, capturedPoints.length, polygonAnalysis, imagePolygonAnalysis]);

  const confirmActiveMeasurement = useCallback(() => {
    const rawPts = capturedPointsRef.current;
    const mode = measureModeRef.current;
    const unit = displayUnitRef.current;

    if (rawPts.some((p) => p.planeMm === null)) {
      return;
    }
    const pts = rawPts.map((p) => p.planeMm as Point2D);

    if ((mode === 'distance' || mode === 'room') && pts.length === 2) {
      const distMm = computePlanarDistanceMm(pts[0], pts[1]);
      frozenRef.current = true;
      setFrozen(true);
      setHistory((prev) => [
        {
          id: `m-${Date.now()}`,
          mode,
          label: `${formatLength(distMm, unit)} (${(distMm / 1000).toFixed(3)} m)`,
          lengthM: Number((distMm / 1000).toFixed(3)),
          timestamp: new Date().toLocaleTimeString(),
        },
        ...prev,
      ]);
    } else if (
      (mode === 'four_point_area' && pts.length === 4) ||
      (mode === 'polygon' && pts.length >= 3)
    ) {
      const poly = analyzePolygonMm(pts);
      if (poly.valid) {
        frozenRef.current = true;
        setFrozen(true);
        setHistory((prev) => [
          {
            id: `m-${Date.now()}`,
            mode,
            label: `Area: ${formatArea(poly.areaM2, unit)} · Perim: ${formatLength(
              poly.perimeterM * 1000,
              unit
            )}`,
            lengthM: poly.rectangleFit?.valid ? Number(poly.rectangleFit.lengthM.toFixed(3)) : undefined,
            widthM: poly.rectangleFit?.valid ? Number(poly.rectangleFit.widthM.toFixed(3)) : undefined,
            areaM2: Number(poly.areaM2.toFixed(4)),
            perimeterM: Number(poly.perimeterM.toFixed(3)),
            isIrregularPolygon: !poly.rectangleFit?.valid,
            timestamp: new Date().toLocaleTimeString(),
          },
          ...prev,
        ]);
      }
    }
  }, []);

  const stopCamera = useCallback(() => {
    if (animIdRef.current !== null) {
      cancelAnimationFrame(animIdRef.current);
      animIdRef.current = null;
    }
    if (arControllerRef.current) {
      try {
        arControllerRef.current.dispose();
      } catch {
        // Ignore
      }
      arControllerRef.current = null;
    }
    if (handLandmarkerRef.current) {
      try {
        handLandmarkerRef.current.close();
      } catch {
        // Ignore
      }
      handLandmarkerRef.current = null;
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
    dualTrackerRef.current.reset();
    setCameraActive(false);
    setTrackingState('IDLE');
    setDualHandStatus('NO HANDS DETECTED');
    setLeftInfo({ detected: false, gesture: 'NONE', conf: 0 });
    setRightInfo({ detected: false, gesture: 'NONE', conf: 0 });
    setReprojErrorPx(null);
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  const initHandLandmarker = async (): Promise<HandLandmarker | null> => {
    try {
      const vision = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
      try {
        const hl = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: '/mediapipe/hand_landmarker.task',
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
        setHandDelegate('GPU');
        return hl;
      } catch {
        const hl = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: '/mediapipe/hand_landmarker.task',
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
        setHandDelegate('CPU');
        return hl;
      }
    } catch {
      return null;
    }
  };

  const drawFrameOverlay = useCallback(
    (
      corners: Point2D[] | null,
      homography: HomographyResult | null,
      dual: DualHandFrameResult | null,
      vw: number,
      vh: number,
      nowMs: number
    ) => {
      const canvas = overlayRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // 1. Calibration Reference Quad
      if (corners && corners.length > 0) {
        ctx.strokeStyle = homography?.valid ? '#34D399' : '#F59E0B';
        ctx.lineWidth = 2;
        if (corners.length === 4) {
          ctx.beginPath();
          ctx.moveTo(corners[0].x, corners[0].y);
          for (let i = 1; i < 4; i++) ctx.lineTo(corners[i].x, corners[i].y);
          ctx.closePath();
          ctx.stroke();
        }
        corners.forEach((c, idx) => {
          ctx.fillStyle = '#34D399';
          ctx.beginPath();
          ctx.arc(c.x, c.y, 4, 0, Math.PI * 2);
          ctx.fill();
          ctx.font = '10px monospace';
          ctx.fillText(`R${idx + 1}`, c.x + 6, c.y - 4);
        });
      }

      // 2. Stored Measurement Points & Polygon / Dimension Overlay (works both calibrated and uncalibrated!)
      const rawPts = capturedPointsRef.current;
      const mode = measureModeRef.current;
      const unit = displayUnitRef.current;
      let activeCursorImg: Point2D | null = null;

      if (dual) {
        const primaryHand = dual.right.detected ? dual.right : dual.left.detected ? dual.left : null;
        if (primaryHand?.cursorNorm) {
          activeCursorImg = normalizedLandmarkToImageCoords(
            primaryHand.cursorNorm,
            vw,
            vh,
            mirrorRef.current
          );
        }
      }

      if (rawPts.length > 0) {
        const allCalibrated = Boolean(homography?.valid) && rawPts.every((p) => p.planeMm !== null);
        const imgPts: Point2D[] = rawPts.map((pt) => {
          if (homography?.valid && pt.planeMm !== null) {
            return applyHomography(homography.planeToImage, pt.planeMm) ?? pt.imgPt;
          }
          return pt.imgPt;
        });

        if (imgPts.length > 0) {
          const isClosedPoly =
            (mode === 'four_point_area' && imgPts.length === 4) ||
            (mode === 'polygon' && imgPts.length >= 3);

          // Polygon fill & border
          ctx.strokeStyle = '#2514ED';
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(imgPts[0].x, imgPts[0].y);
          for (let i = 1; i < imgPts.length; i++) ctx.lineTo(imgPts[i].x, imgPts[i].y);
          if (isClosedPoly) {
            ctx.closePath();
            ctx.fillStyle = 'rgba(37, 20, 237, 0.25)';
            ctx.fill();
          }
          ctx.stroke();

          // Live preview edge from last captured point to active fingertip cursor
          if (!isClosedPoly && !frozenRef.current && activeCursorImg && imgPts.length > 0) {
            const lastImg = imgPts[imgPts.length - 1];
            ctx.save();
            ctx.setLineDash([6, 4]);
            ctx.strokeStyle = 'rgba(231, 232, 239, 0.75)';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(lastImg.x, lastImg.y);
            ctx.lineTo(activeCursorImg.x, activeCursorImg.y);
            ctx.stroke();
            ctx.restore();
          }

          // Edge length labels (ONLY when calibrated — never fabricate metric lengths)
          if (allCalibrated) {
            const edgeCount = isClosedPoly ? imgPts.length : imgPts.length - 1;
            for (let i = 0; i < edgeCount; i++) {
              const j = (i + 1) % imgPts.length;
              const dMm = computePlanarDistanceMm(rawPts[i].planeMm!, rawPts[j].planeMm!);
              const mx = (imgPts[i].x + imgPts[j].x) / 2;
              const my = (imgPts[i].y + imgPts[j].y) / 2;
              const txt = formatLength(dMm, unit);
              ctx.fillStyle = 'rgba(8, 8, 12, 0.85)';
              ctx.fillRect(mx - 32, my - 10, 64, 16);
              ctx.fillStyle = '#FFFFFF';
              ctx.font = '10px monospace';
              ctx.fillText(txt, mx - 26, my + 2);
            }
          }

          // Centroid floating area label (calibrated metric area OR uncalibrated notice)
          if (isClosedPoly) {
            if (allCalibrated) {
              const poly = analyzePolygonMm(rawPts.map((p) => p.planeMm as Point2D));
              if (poly.valid && homography?.valid) {
                const centImg = applyHomography(homography.planeToImage, poly.centroidMm);
                if (centImg) {
                  const areaTxt = formatArea(poly.areaM2, unit);
                  ctx.fillStyle = 'rgba(8, 8, 12, 0.9)';
                  ctx.strokeStyle = '#2514ED';
                  ctx.lineWidth = 1.5;
                  ctx.fillRect(centImg.x - 55, centImg.y - 14, 110, 24);
                  ctx.strokeRect(centImg.x - 55, centImg.y - 14, 110, 24);
                  ctx.fillStyle = '#FFFFFF';
                  ctx.font = 'bold 12px monospace';
                  ctx.fillText(areaTxt, centImg.x - 42, centImg.y + 2);
                }
              }
            } else {
              const imgPoly = analyzeImagePolygon(imgPts);
              if (imgPoly.valid) {
                const cx = imgPoly.centroidPx.x;
                const cy = imgPoly.centroidPx.y;
                const notice = 'CALIBRATION REQUIRED FOR METRIC AREA';
                ctx.fillStyle = 'rgba(8, 8, 12, 0.9)';
                ctx.strokeStyle = '#F59E0B';
                ctx.lineWidth = 1.5;
                ctx.fillRect(cx - 125, cy - 12, 250, 22);
                ctx.strokeRect(cx - 125, cy - 12, 250, 22);
                ctx.fillStyle = '#FCD34D';
                ctx.font = 'bold 10px monospace';
                ctx.fillText(notice, cx - 118, cy + 3);
              }
            }
          }

          // Endpoint markers A, B, C, D... with glowing confirmation pulse
          const pointLabels = ['A', 'B', 'C', 'D'];
          const pulseActive = nowMs < pulseUntilRef.current;
          imgPts.forEach((pt, idx) => {
            if (pulseActive && idx === imgPts.length - 1) {
              ctx.save();
              ctx.strokeStyle = 'rgba(34, 211, 238, 0.9)';
              ctx.lineWidth = 2.5;
              ctx.beginPath();
              ctx.arc(pt.x, pt.y, 16, 0, Math.PI * 2);
              ctx.stroke();
              ctx.restore();
            }
            ctx.save();
            ctx.shadowColor = '#22D3EE';
            ctx.shadowBlur = 10;
            ctx.fillStyle = '#FFFFFF';
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 6, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();

            ctx.strokeStyle = rawPts[idx]?.source === 'Right' ? '#A78BFA' : '#22D3EE';
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 6, 0, Math.PI * 2);
            ctx.stroke();

            const lbl = pointLabels[idx] ?? `P${idx + 1}`;
            ctx.fillStyle = '#FFFFFF';
            ctx.font = 'bold 12px monospace';
            ctx.fillText(lbl, pt.x + 9, pt.y - 7);
          });
        }
      }

      // 3. Dual-Hand Skeletons & Distinguishable Cursors (Left = Cyan, Right = Violet)
      if (dual) {
        const handsToRender: Array<{ hand: DualHandFrameResult['left']; color: string; label: string }> = [
          { hand: dual.left, color: '#22D3EE', label: 'L' },
          { hand: dual.right, color: '#A78BFA', label: 'R' },
        ];

        handsToRender.forEach(({ hand, color, label }) => {
          if (!hand.detected) return;
          const imgPts = hand.landmarks.map((lm) =>
            normalizedLandmarkToImageCoords(lm, vw, vh, mirrorRef.current)
          );

          if (showSkeletonRef.current) {
            ctx.strokeStyle = color;
            ctx.lineWidth = 1.5;
            HAND_CONNECTIONS.forEach(([a, b]) => {
              const pa = imgPts[a];
              const pb = imgPts[b];
              if (!pa || !pb) return;
              ctx.beginPath();
              ctx.moveTo(pa.x, pa.y);
              ctx.lineTo(pb.x, pb.y);
              ctx.stroke();
            });
            imgPts.forEach((pt, idx) => {
              ctx.fillStyle = idx === 8 || idx === 4 ? '#FFFFFF' : color;
              ctx.beginPath();
              ctx.arc(pt.x, pt.y, idx === 8 ? 5 : 2.5, 0, Math.PI * 2);
              ctx.fill();
            });
          }

          const tip = imgPts[8];
          if (tip) {
            ctx.strokeStyle = hand.gesture === 'PINCH' ? '#34D399' : color;
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            ctx.arc(tip.x, tip.y, hand.gesture === 'PINCH' ? 12 : 9, 0, Math.PI * 2);
            ctx.stroke();
            ctx.fillStyle = color;
            ctx.font = 'bold 10px monospace';
            ctx.fillText(label, tip.x + 12, tip.y + 4);
          }
        });
      }
    },
    []
  );

  const capturePointFromImageCoord = useCallback(
    (imgPt: Point2D, source: CaptureSource, nowMs: number) => {
      if (frozenRef.current) {
        setDebugInfo((d) => ({
          ...d,
          rejectedReason: 'Measurement is frozen — press Reset or Undo.',
        }));
        return;
      }

      const hom = latestHomographyRef.current;
      const planePt = hom?.valid ? applyHomography(hom.imageToPlane, imgPt) : null;
      const mode = measureModeRef.current;
      const prev = capturedPointsRef.current;

      if (mode === 'four_point_area' && prev.length >= 4) {
        setDebugInfo((d) => ({
          ...d,
          rejectedReason: '4/4 polygon complete — press Undo or Reset to recapture.',
        }));
        return;
      }

      // Duplicate check (5 mm if calibrated, 12 px if uncalibrated)
      const isDuplicate = prev.some((existing) => {
        if (planePt && existing.planeMm) {
          return computePlanarDistanceMm(existing.planeMm, planePt) < 5;
        }
        return Math.hypot(existing.imgPt.x - imgPt.x, existing.imgPt.y - imgPt.y) < 12;
      });
      if (isDuplicate) {
        setDebugInfo((d) => ({
          ...d,
          rejectedReason: 'Duplicate point ignored (too close to existing point).',
        }));
        return;
      }

      const newPoint: CapturedMeasurementPoint = {
        id: nextPointIdRef.current++,
        imgPt,
        planeMm: planePt,
        source,
        capturedAtMs: nowMs,
      };

      const nextList =
        (mode === 'distance' || mode === 'room') && prev.length >= 2
          ? [newPoint]
          : [...prev, newPoint];

      // Update ref synchronously so same-frame or consecutive-hand pinches & rAF never see stale state
      capturedPointsRef.current = nextList;
      pulseUntilRef.current = nowMs + 450;
      setCapturedPoints(nextList);

      const pointLabels = ['A', 'B', 'C', 'D'];
      const label = pointLabels[nextList.length - 1] ?? `P${nextList.length}`;
      setDebugInfo((d) => ({
        ...d,
        lastCaptureEvent: `${source} -> Point ${label} (${Math.round(imgPt.x)}, ${Math.round(imgPt.y)})${
          planePt ? '' : ' [Uncalibrated]'
        }`,
        rejectedReason: null,
        calibrationValid: Boolean(hom?.valid),
      }));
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
          ? { deviceId: { exact: selectedDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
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

      const [arController, handLandmarker] = await Promise.all([
        ARController.initWithDimensions(vw, vh, '/ar/camera_para.dat'),
        initHandLandmarker(),
      ]);

      arControllerRef.current = arController;
      handLandmarkerRef.current = handLandmarker;

      const hiroId = await arController.loadMarker('/ar/patt.hiro');
      let frameHiroCorners: Point2D[] | null = null;
      arController.addEventListener('getMarker', (ev: any) => {
        const marker = ev?.data?.marker;
        if (marker && marker.idPatt === hiroId && Array.isArray(marker.vertex) && marker.vertex.length === 4) {
          frameHiroCorners = marker.vertex.map((v: number[]) => ({
            x: mirrorRef.current ? vw - v[0] : v[0],
            y: v[1],
          }));
        }
      });

      setCameraActive(true);
      setTrackingState('CALIBRATION REQUIRED');
      setDualHandStatus('NO HANDS DETECTED');

      let lastVideoTime = -1;
      let lastHandRunMs = 0;
      let lastStatusSnapshot = '';
      let lastDebugSnapshot = '';
      let lastDualResult: DualHandFrameResult | null = null;
      let syntheticHandFrame: {
        landmarks: HandLandmark[][];
        handednesses?: Array<Array<{ categoryName?: string; score?: number }>>;
        expiresAtMs: number;
      } | null = null;

      const onSyntheticHandFrame = (ev: Event) => {
        const detail = (ev as CustomEvent).detail;
        if (detail && Array.isArray(detail.landmarks)) {
          syntheticHandFrame = {
            landmarks: detail.landmarks,
            handednesses: detail.handednesses,
            expiresAtMs: performance.now() + 200,
          };
        }
      };
      window.addEventListener('vortex:hand-frame', onSyntheticHandFrame);
      const cleanupSyntheticListener = () => {
        window.removeEventListener('vortex:hand-frame', onSyntheticHandFrame);
      };
      // Ensure listener is removed when stopCamera cancels animId
      const origCancel = animIdRef.current;
      void origCancel;
      stream.getTracks().forEach((t) => {
        t.addEventListener('ended', cleanupSyntheticListener, { once: true });
      });

      const tick = () => {
        animIdRef.current = requestAnimationFrame(tick);
        if (video.readyState < video.HAVE_CURRENT_DATA) return;

        const curVw = video.videoWidth || vw;
        const curVh = video.videoHeight || vh;
        if (overlayRef.current && (overlayRef.current.width !== curVw || overlayRef.current.height !== curVh)) {
          overlayRef.current.width = curVw;
          overlayRef.current.height = curVh;
        }

        const nowMs = performance.now();
        let activeCorners: Point2D[] | null = null;
        let hom: HomographyResult | null = null;

        // 1. Planar Calibration
        if (calibModeRef.current === 'hiro') {
          frameHiroCorners = null;
          try {
            arController.process(video);
          } catch {
            // Ignore frame decode error
          }
          if (frameHiroCorners) {
            activeCorners = frameHiroCorners;
            hom = computePlanarHomography(frameHiroCorners, markerSizeMm);
            if (hom.valid) {
              hadMarkerRef.current = true;
              latestHomographyRef.current = hom;
              setTrackingState('TRACKING ACTIVE');
              setReprojErrorPx(hom.reprojectionErrorPx);
            } else {
              latestHomographyRef.current = null;
              setTrackingState('CALIBRATION REQUIRED');
            }
          } else {
            latestHomographyRef.current = null;
            setTrackingState(hadMarkerRef.current ? 'TRACKING LOST' : 'CALIBRATION REQUIRED');
          }
        } else {
          activeCorners = manualCornersRef.current;
          if (manualCornersRef.current.length === 4) {
            hom = computeRectangularHomography(
              manualCornersRef.current,
              rectRefWidthMm,
              rectRefHeightMm
            );
            if (hom.valid) {
              latestHomographyRef.current = hom;
              setTrackingState('TRACKING ACTIVE');
              setReprojErrorPx(hom.reprojectionErrorPx);
            } else {
              latestHomographyRef.current = null;
              setTrackingState('CALIBRATION REQUIRED');
            }
          } else {
            latestHomographyRef.current = null;
            setTrackingState('CALIBRATION REQUIRED');
          }
        }

        // 2. Dual-Hand Landmark & Gesture Tracking
        const hasSynthetic = Boolean(syntheticHandFrame && nowMs <= syntheticHandFrame.expiresAtMs);
        if (
          handEnabledRef.current &&
          (handLandmarkerRef.current || hasSynthetic) &&
          (hasSynthetic || video.currentTime !== lastVideoTime) &&
          nowMs - lastHandRunMs >= 28
        ) {
          lastVideoTime = video.currentTime;
          lastHandRunMs = nowMs;

          try {
            const res = hasSynthetic
              ? {
                  landmarks: syntheticHandFrame!.landmarks,
                  handednesses: syntheticHandFrame!.handednesses,
                }
              : handLandmarkerRef.current!.detectForVideo(video, nowMs);

            const dual = dualTrackerRef.current.update(
              (res.landmarks ?? []) as HandLandmark[][],
              res.handednesses,
              mirrorRef.current,
              nowMs
            );
            lastDualResult = dual;

            const snap = `${dual.status}|${dual.left.gesture}|${dual.right.gesture}`;
            if (snap !== lastStatusSnapshot) {
              lastStatusSnapshot = snap;
              setDualHandStatus(dual.status);
              setLeftInfo({
                detected: dual.left.detected,
                gesture: dual.left.gesture,
                conf: dual.left.confidence,
              });
              setRightInfo({
                detected: dual.right.detected,
                gesture: dual.right.gesture,
                conf: dual.right.confidence,
              });
            }

            const leftTipImg = dual.left.cursorNorm
              ? normalizedLandmarkToImageCoords(dual.left.cursorNorm, curVw, curVh, mirrorRef.current)
              : null;
            const rightTipImg = dual.right.cursorNorm
              ? normalizedLandmarkToImageCoords(dual.right.cursorNorm, curVw, curVh, mirrorRef.current)
              : null;
            const detectedCount = (dual.left.detected ? 1 : 0) + (dual.right.detected ? 1 : 0);
            const dbgSnap = `${detectedCount}|${dual.left.gesture}|${dual.right.gesture}|${dual.left.pinchEvent}|${dual.right.pinchEvent}|${Boolean(hom?.valid)}|${leftTipImg ? `${Math.round(leftTipImg.x)},${Math.round(leftTipImg.y)}` : '-'}|${rightTipImg ? `${Math.round(rightTipImg.x)},${Math.round(rightTipImg.y)}` : '-'}`;
            if (dbgSnap !== lastDebugSnapshot) {
              lastDebugSnapshot = dbgSnap;
              setDebugInfo((prev) => ({
                ...prev,
                detectedHands: detectedCount,
                leftGesture: dual.left.gesture,
                rightGesture: dual.right.gesture,
                leftPinchEvent:
                  dual.left.pinchEvent !== 'NONE' ? dual.left.pinchEvent : prev.leftPinchEvent,
                rightPinchEvent:
                  dual.right.pinchEvent !== 'NONE' ? dual.right.pinchEvent : prev.rightPinchEvent,
                leftTip: leftTipImg ? `(${Math.round(leftTipImg.x)}, ${Math.round(leftTipImg.y)})` : '—',
                rightTip: rightTipImg ? `(${Math.round(rightTipImg.x)}, ${Math.round(rightTipImg.y)})` : '—',
                calibrationValid: Boolean(hom?.valid),
              }));
            }

            if (gestureEnabledRef.current) {
              // Deterministic simultaneous or single-hand pinch capture (has priority over confirm/reset)
              if (dual.captureOrder.length > 0) {
                dual.captureOrder.forEach((side: HandSide) => {
                  const hand = side === 'Left' ? dual.left : dual.right;
                  if (hand.cursorNorm) {
                    const imgPt = normalizedLandmarkToImageCoords(
                      hand.cursorNorm,
                      curVw,
                      curVh,
                      mirrorRef.current
                    );
                    capturePointFromImageCoord(imgPt, side, nowMs);
                  }
                });
              } else if (
                dual.left.action === 'CONFIRM_MEASUREMENT' ||
                dual.right.action === 'CONFIRM_MEASUREMENT'
              ) {
                confirmActiveMeasurement();
              } else if (
                dual.left.action === 'RESET_MEASUREMENT' ||
                dual.right.action === 'RESET_MEASUREMENT'
              ) {
                capturedPointsRef.current = [];
                frozenRef.current = false;
                setCapturedPoints([]);
                setFrozen(false);
              }
            }
          } catch {
            // Ignore transient MediaPipe frame errors
          }
        }

        drawFrameOverlay(activeCorners, hom, lastDualResult, curVw, curVh, nowMs);
      };

      tick();
    } catch (err: any) {
      stopCamera();
      setCameraError(err?.message || 'Camera permission denied or webcam unavailable.');
    }
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = overlayRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const imgPt = clientPointToVideoImageCoords(
      e.clientX,
      e.clientY,
      rect,
      canvas.width,
      canvas.height
    );
    if (!imgPt) return;

    if (calibrationMode === 'manual_rect' && manualCornersPx.length < 4) {
      setManualCornersPx((prev) => [...prev, imgPt]);
      return;
    }

    capturePointFromImageCoord(imgPt, 'Click', performance.now());
  };

  const handleResetPoints = () => {
    capturedPointsRef.current = [];
    frozenRef.current = false;
    setCapturedPoints([]);
    setFrozen(false);
    setDebugInfo((d) => ({ ...d, rejectedReason: null }));
  };

  const handleUndoPoint = () => {
    frozenRef.current = false;
    setFrozen(false);
    const next = capturedPointsRef.current.slice(0, -1);
    capturedPointsRef.current = next;
    setCapturedPoints(next);
    setDebugInfo((d) => ({ ...d, rejectedReason: null }));
  };

  // Room & Material Estimator Calculations (supports direct polygon area override!)
  const roomMetrics = useMemo(() => {
    const base = computeRoomMetrics(room);
    if (overrideFloorAreaM2 !== null && overrideFloorAreaM2 > 0) {
      return {
        ...base,
        floorAreaM2: overrideFloorAreaM2,
        volumeM3: overrideFloorAreaM2 * room.heightM,
      };
    }
    return base;
  }, [room, overrideFloorAreaM2]);

  const tileEstimate = useMemo(
    () => estimateFlooringTiles(roomMetrics.floorAreaM2, tileSpec),
    [roomMetrics.floorAreaM2, tileSpec]
  );
  const paintEstimate = useMemo(
    () => estimatePaint(roomMetrics.wallAreaM2, paintSpec),
    [roomMetrics.wallAreaM2, paintSpec]
  );
  const concreteEstimate = useMemo(
    () =>
      overrideFloorAreaM2 !== null && overrideFloorAreaM2 > 0
        ? {
            volumeM3: overrideFloorAreaM2 * (concreteSpec.slabThicknessMm / 1000),
            estimatedCost:
              overrideFloorAreaM2 * (concreteSpec.slabThicknessMm / 1000) * concreteSpec.pricePerM3,
          }
        : estimateConcrete(room.lengthM, room.widthM, concreteSpec),
    [overrideFloorAreaM2, room.lengthM, room.widthM, concreteSpec]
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
      setMilpError(err?.message || 'Solver optimization failed.');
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
      return { name: s.name, packages: pkgs, coverage: cov, cost: pkgs * s.pricePerPackage };
    });
    return {
      rows,
      totalCoverage,
      excess: Math.max(0, totalCoverage - activeRequiredCoverage),
    };
  }, [milpResult, suppliers, activeRequiredCoverage]);

  const handleUseMeasuredArea = () => {
    if (polygonAnalysis?.valid) {
      setOverrideFloorAreaM2(Number(polygonAnalysis.areaM2.toFixed(4)));
      if (polygonAnalysis.rectangleFit?.valid) {
        setRoom((r) => ({
          ...r,
          lengthM: Number(polygonAnalysis.rectangleFit!.lengthM.toFixed(3)),
          widthM: Number(polygonAnalysis.rectangleFit!.widthM.toFixed(3)),
          lengthSource: 'CAMERA',
          widthSource: 'CAMERA',
        }));
      }
      if (isFullscreenAR) {
        exitFullscreenAR();
      }
    }
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6 font-sans">
      {/* Header & Operational Status Badges */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-graphite-border pb-5">
        <div>
          <div className="flex items-center gap-2 text-[11px] font-mono text-ash uppercase tracking-widest mb-1">
            <Hand className="w-3.5 h-3.5 text-electric" />
            <span>VØRTEX Spatial · Fullscreen Dual-Hand AR &amp; Polygon Measurement</span>
          </div>
          <h1 className="text-2xl font-display font-bold text-silver tracking-tight">
            SPATIAL LAB — Dual-Hand Gesture AR &amp; Estimator
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] uppercase tracking-wider">
          <span
            className={`px-2 py-1 border ${
              cameraActive ? 'bg-emerald-950/60 border-emerald-700 text-emerald-300' : 'border-steel/40 text-ash'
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

          <span
            className={`px-2 py-1 border ${
              dualHandStatus === '2 HANDS TRACKED'
                ? 'bg-emerald-950/60 border-emerald-700 text-emerald-300'
                : dualHandStatus !== 'NO HANDS DETECTED'
                ? 'border-cyan-500/70 text-cyan-300'
                : 'border-steel/40 text-ash'
            }`}
          >
            {dualHandStatus}
          </span>

          <span
            className={`px-2 py-1 border ${
              apiStatus === 'online'
                ? 'bg-emerald-950/60 border-emerald-700 text-emerald-300'
                : 'border-rose-800 text-rose-300'
            }`}
          >
            {apiStatus === 'online' ? 'SOLVER CONNECTED' : 'SOLVER OFFLINE'}
          </span>
        </div>
      </div>

      {/* Split-Screen Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* LEFT WORKSPACE: Camera & Fullscreen Host */}
        <div className="xl:col-span-7 space-y-4">
          <div className="p-4 bg-obsidian-surface border border-graphite-border rounded-sm space-y-3">
            {/* Primary Action Bar */}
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
                  onClick={enterFullscreenAR}
                  className="px-3.5 py-2 bg-graphite hover:bg-graphite-light border border-electric text-chrome font-mono text-xs uppercase rounded-sm flex items-center gap-1.5"
                >
                  <Maximize2 className="w-3.5 h-3.5 text-electric" />
                  <span>LAUNCH GESTURE AR</span>
                </button>
              </div>

              {/* Measurement Modes */}
              <div className="flex flex-wrap items-center gap-1 font-mono text-[11px]">
                {([
                  { id: 'distance', label: 'Distance', icon: Ruler },
                  { id: 'four_point_area', label: 'FOUR-POINT AREA', icon: Square },
                  { id: 'polygon', label: 'Polygon', icon: Pentagon },
                  { id: 'room', label: 'Room', icon: Home },
                ] as const).map((m) => {
                  const Icon = m.icon;
                  return (
                    <button
                      key={m.id}
                      onClick={() => {
                        setMeasureMode(m.id);
                        handleResetPoints();
                      }}
                      className={`px-2 py-1.5 border rounded-sm flex items-center gap-1 ${
                        measureMode === m.id
                          ? 'bg-graphite border-electric text-chrome'
                          : 'border-graphite-border text-ash'
                      }`}
                    >
                      <Icon className="w-3 h-3" />
                      <span>{m.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Hand Tracking & Gesture Toggles */}
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
              <button
                onClick={() => setHandTrackingEnabled((v) => !v)}
                className={`px-2.5 py-1 border rounded-sm flex items-center gap-1 ${
                  handTrackingEnabled ? 'border-emerald-700 bg-emerald-950/40 text-emerald-300' : 'border-graphite-border text-ash'
                }`}
              >
                <Hand className="w-3 h-3" />
                <span>HAND TRACKING: {handTrackingEnabled ? 'ON' : 'OFF'}</span>
              </button>

              <button
                onClick={() => setGestureControlEnabled((v) => !v)}
                disabled={!handTrackingEnabled}
                className={`px-2.5 py-1 border rounded-sm ${
                  gestureControlEnabled && handTrackingEnabled
                    ? 'border-electric bg-electric/20 text-chrome'
                    : 'border-graphite-border text-ash'
                }`}
              >
                GESTURE CONTROL: {gestureControlEnabled ? 'ON' : 'OFF'}
              </button>

              <button
                onClick={() => setShowSkeleton((v) => !v)}
                className="px-2.5 py-1 border border-graphite-border text-ash hover:text-chrome rounded-sm flex items-center gap-1"
              >
                <Eye className="w-3 h-3" />
                <span>Skeleton: {showSkeleton ? 'Shown' : 'Hidden'}</span>
              </button>

              <button
                onClick={() => setShowDebugHud((v) => !v)}
                className={`px-2.5 py-1 border rounded-sm flex items-center gap-1 ${
                  showDebugHud
                    ? 'border-amber-600 bg-amber-950/40 text-amber-200'
                    : 'border-graphite-border text-ash hover:text-chrome'
                }`}
              >
                <Bug className="w-3 h-3" />
                <span>DEBUG HUD: {showDebugHud ? 'ON' : 'OFF'}</span>
              </button>

              <button
                onClick={() => setMirrorVideo((v) => !v)}
                className="px-2.5 py-1 border border-graphite-border text-ash hover:text-chrome rounded-sm flex items-center gap-1"
              >
                <FlipHorizontal2 className="w-3 h-3" />
                <span>Mirror: {mirrorVideo ? 'ON' : 'OFF'}</span>
              </button>

              <select
                value={displayUnit}
                onChange={(e) => setDisplayUnit(e.target.value as DisplayUnit)}
                className="px-2 py-1 bg-obsidian border border-graphite-border text-chrome rounded-sm"
              >
                <option value="m">Units: m / m²</option>
                <option value="cm">Units: cm / cm²</option>
                <option value="mm">Units: mm / mm²</option>
                <option value="ft">Units: ft / ft²</option>
              </select>
            </div>

            {/* Calibration Row */}
            <div className="grid grid-cols-1 sm:grid-cols-4 gap-2 font-mono text-xs">
              <div>
                <label className="text-[10px] text-violet-muted uppercase block mb-1">Reference</label>
                <select
                  value={calibrationMode}
                  onChange={(e) => {
                    setCalibrationMode(e.target.value as CalibrationMode);
                    setManualCornersPx([]);
                  }}
                  className="w-full px-2 py-1.5 bg-obsidian border border-graphite-border text-chrome rounded-sm"
                >
                  <option value="hiro">Hiro Marker</option>
                  <option value="manual_rect">Manual Rect / A4</option>
                </select>
              </div>

              {calibrationMode === 'hiro' ? (
                <div>
                  <label className="text-[10px] text-violet-muted uppercase block mb-1">Marker Size (mm)</label>
                  <input
                    type="number"
                    min={10}
                    max={2000}
                    value={markerSizeMm}
                    onChange={(e) => setMarkerSizeMm(Math.max(10, Number(e.target.value) || 100))}
                    className="w-full px-2 py-1.5 bg-obsidian border border-graphite-border text-chrome rounded-sm"
                  />
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-1">
                  <div>
                    <label className="text-[10px] text-violet-muted uppercase block mb-1">Ref W</label>
                    <input
                      type="number"
                      value={rectRefWidthMm}
                      onChange={(e) => setRectRefWidthMm(Math.max(10, Number(e.target.value) || 210))}
                      className="w-full px-2 py-1.5 bg-obsidian border border-graphite-border text-chrome rounded-sm"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-violet-muted uppercase block mb-1">Ref H</label>
                    <input
                      type="number"
                      value={rectRefHeightMm}
                      onChange={(e) => setRectRefHeightMm(Math.max(10, Number(e.target.value) || 297))}
                      className="w-full px-2 py-1.5 bg-obsidian border border-graphite-border text-chrome rounded-sm"
                    />
                  </div>
                </div>
              )}

              <div>
                <label className="text-[10px] text-violet-muted uppercase block mb-1">Camera Source</label>
                <select
                  value={selectedDeviceId}
                  onChange={(e) => setSelectedDeviceId(e.target.value)}
                  className="w-full px-2 py-1.5 bg-obsidian border border-graphite-border text-chrome rounded-sm"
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
                {calibrationMode === 'manual_rect' ? (
                  <button
                    onClick={() => setManualCornersPx([])}
                    className="w-full px-2 py-1.5 bg-graphite border border-graphite-border text-chrome rounded-sm text-[11px] uppercase"
                  >
                    Corners ({manualCornersPx.length}/4)
                  </button>
                ) : (
                  <a
                    href="/ar/hiro.png"
                    download="vortex-hiro-marker.png"
                    className="w-full px-2 py-1.5 bg-graphite hover:bg-graphite-light border border-graphite-border text-chrome rounded-sm flex items-center justify-center gap-1 uppercase text-[11px]"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>Hiro Marker</span>
                  </a>
                )}
              </div>
            </div>

            {cameraError && (
              <div className="p-2.5 bg-rose-950/30 border border-rose-800 rounded-sm text-xs font-mono text-rose-200 flex items-center gap-2">
                <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
                <span>{cameraError}</span>
              </div>
            )}

            {/* FULLSCREEN-CAPABLE CAMERA VIEWPORT */}
            <div
              ref={fullscreenHostRef}
              className={
                isFullscreenAR
                  ? 'fixed inset-0 z-[100] bg-obsidian flex items-center justify-center overflow-hidden'
                  : 'relative h-[400px] bg-obsidian border border-graphite-border rounded-sm overflow-hidden flex items-center justify-center'
              }
            >
              <video
                ref={videoRef}
                playsInline
                muted
                className={`w-full h-full object-contain ${cameraActive ? 'block' : 'hidden'} ${
                  mirrorVideo ? '-scale-x-100' : ''
                }`}
              />
              <canvas
                ref={overlayRef}
                onClick={handleCanvasClick}
                className={`absolute inset-0 w-full h-full object-contain ${
                  cameraActive ? 'cursor-crosshair' : 'pointer-events-none'
                }`}
              />

              {/* Fullscreen Translucent Dark HUD */}
              {isFullscreenAR && (
                <>
                  {/* Top-Left HUD */}
                  <div className="absolute top-4 left-4 bg-[#08080C]/80 backdrop-blur-sm border border-graphite-border px-3.5 py-2.5 rounded-sm font-mono text-[11px] space-y-1">
                    <div className="text-chrome font-bold tracking-wider">VØRTEX SPATIAL AR</div>
                    <div className="flex items-center gap-2 text-[10px]">
                      <span className={cameraActive ? 'text-emerald-300' : 'text-amber-300'}>
                        {cameraActive ? 'CAMERA ACTIVE' : 'CAMERA STANDBY'}
                      </span>
                      <span className="text-steel">·</span>
                      <span className={trackingState === 'TRACKING ACTIVE' ? 'text-emerald-300' : 'text-amber-300'}>
                        {trackingState === 'IDLE' ? 'CALIBRATION REQUIRED' : trackingState}
                      </span>
                    </div>
                    {fourPointProgressLabel && (
                      <div className="text-cyan-300 text-[10px]">{fourPointProgressLabel}</div>
                    )}
                  </div>

                  {/* Top-Right HUD */}
                  <div className="absolute top-4 right-4 flex flex-col items-end gap-2 font-mono text-[10px]">
                    <div className="bg-[#08080C]/80 backdrop-blur-sm border border-graphite-border px-3 py-2 rounded-sm flex items-center gap-3">
                      <span className={leftInfo.detected ? 'text-cyan-300' : 'text-ash'}>
                        LEFT: {leftInfo.detected ? leftInfo.gesture : 'OFF'}
                      </span>
                      <span className="text-steel">|</span>
                      <span className={rightInfo.detected ? 'text-violet-300' : 'text-ash'}>
                        RIGHT: {rightInfo.detected ? rightInfo.gesture : 'OFF'}
                      </span>
                      <span className="text-steel">|</span>
                      <span className="text-chrome">{dualHandStatus}</span>
                    </div>

                    <button
                      onClick={exitFullscreenAR}
                      className="px-3 py-1.5 bg-[#08080C]/85 hover:bg-rose-950 border border-rose-700 text-rose-200 rounded-sm uppercase flex items-center gap-1.5"
                    >
                      <Minimize2 className="w-3.5 h-3.5" />
                      <span>Exit Fullscreen (Esc)</span>
                    </button>
                  </div>

                  {/* Floating Polygon Result Panel in Fullscreen */}
                  {polygonAnalysis?.valid && (
                    <div className="absolute right-4 top-28 bg-[#08080C]/85 backdrop-blur-sm border border-electric p-3 rounded-sm font-mono text-[11px] w-64 space-y-2">
                      <div className="text-chrome font-bold uppercase border-b border-graphite-border pb-1">
                        Area Measurement
                      </div>
                      <div className="flex justify-between">
                        <span className="text-violet-muted">Area</span>
                        <span className="text-chrome font-bold">{formatArea(polygonAnalysis.areaM2, displayUnit)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-violet-muted">Perimeter</span>
                        <span className="text-chrome">{formatLength(polygonAnalysis.perimeterM * 1000, displayUnit)}</span>
                      </div>
                      <div className="text-[10px] text-violet-muted">
                        Edges: {polygonAnalysis.edgeLengthsMm.map((d) => formatLength(d, displayUnit)).join(' · ')}
                      </div>
                      <button
                        onClick={handleUseMeasuredArea}
                        className="w-full py-1.5 bg-electric hover:bg-electric-glow text-white rounded-sm uppercase text-[10px] font-semibold"
                      >
                        USE MEASURED AREA
                      </button>
                    </div>
                  )}

                  {!isCalibratedMeasurement && capturedPoints.length >= 3 && (
                    <div className="absolute right-4 top-28 bg-[#08080C]/90 backdrop-blur-sm border border-amber-600 p-3 rounded-sm font-mono text-[11px] w-64 space-y-1.5">
                      <div className="text-amber-300 font-bold uppercase">
                        CALIBRATION REQUIRED FOR METRIC AREA
                      </div>
                      <div className="text-[10px] text-violet-muted">
                        {imagePolygonAnalysis?.valid
                          ? 'Visual polygon captured. Point camera at Hiro marker or set 4 reference corners for metric units.'
                          : imagePolygonAnalysis?.reason || 'Place valid sequential polygon corners.'}
                      </div>
                    </div>
                  )}

                  {/* Toggleable Diagnostic Debug HUD in Fullscreen */}
                  {showDebugHud && (
                    <div
                      data-testid="spatial-debug-hud"
                      className="absolute left-4 top-24 bg-[#08080C]/90 backdrop-blur-sm border border-amber-700 p-3 rounded-sm font-mono text-[10px] w-72 space-y-1 text-ash"
                    >
                      <div className="text-amber-300 font-bold uppercase border-b border-graphite-border pb-1">
                        Pinch Capture Diagnostics
                      </div>
                      <div>Detected Hands: <span className="text-chrome">{debugInfo.detectedHands}</span></div>
                      <div>Left Gesture: <span className="text-cyan-300">{debugInfo.leftGesture}</span> (Pinch: {debugInfo.leftPinchEvent})</div>
                      <div>Right Gesture: <span className="text-violet-300">{debugInfo.rightGesture}</span> (Pinch: {debugInfo.rightPinchEvent})</div>
                      <div>Left Tip: <span className="text-chrome">{debugInfo.leftTip}</span></div>
                      <div>Right Tip: <span className="text-chrome">{debugInfo.rightTip}</span></div>
                      <div>Last Capture: <span className="text-emerald-300">{debugInfo.lastCaptureEvent}</span></div>
                      <div>Calibration: <span className={debugInfo.calibrationValid ? 'text-emerald-300' : 'text-amber-300'}>{debugInfo.calibrationValid ? 'VALID' : 'UNCALIBRATED'}</span></div>
                      <div>Captured Points: <span className="text-chrome">{capturedPoints.length}</span></div>
                      <div>
                        Polygon:{' '}
                        <span className="text-chrome">
                          {polygonAnalysis
                            ? polygonAnalysis.valid
                              ? 'VALID (CALIBRATED)'
                              : `INVALID (${polygonAnalysis.reason})`
                            : imagePolygonAnalysis
                            ? imagePolygonAnalysis.valid
                              ? 'VALID (VISUAL)'
                              : `INVALID (${imagePolygonAnalysis.reason})`
                            : 'INCOMPLETE'}
                        </span>
                      </div>
                      {debugInfo.rejectedReason && (
                        <div className="text-rose-300">Rejected: {debugInfo.rejectedReason}</div>
                      )}
                    </div>
                  )}

                  {/* Bottom Fullscreen HUD */}
                  <div className="absolute bottom-4 left-1/2 -translate-x-1/2 bg-[#08080C]/85 backdrop-blur-sm border border-graphite-border px-3 py-2 rounded-sm flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                    {!cameraActive && (
                      <button
                        onClick={startCamera}
                        className="px-2.5 py-1 bg-electric text-white rounded-sm uppercase"
                      >
                        Start Camera
                      </button>
                    )}
                    <button
                      onClick={() => { setMeasureMode('distance'); handleResetPoints(); }}
                      className={`px-2 py-1 border rounded-sm ${measureMode === 'distance' ? 'border-electric text-chrome bg-graphite' : 'border-graphite-border text-ash'}`}
                    >
                      Distance
                    </button>
                    <button
                      onClick={() => { setMeasureMode('four_point_area'); handleResetPoints(); }}
                      className={`px-2 py-1 border rounded-sm ${measureMode === 'four_point_area' ? 'border-electric text-chrome bg-graphite' : 'border-graphite-border text-ash'}`}
                    >
                      4-Point Area
                    </button>
                    <button
                      onClick={() => { setMeasureMode('polygon'); handleResetPoints(); }}
                      className={`px-2 py-1 border rounded-sm ${measureMode === 'polygon' ? 'border-electric text-chrome bg-graphite' : 'border-graphite-border text-ash'}`}
                    >
                      Polygon
                    </button>
                    <button onClick={handleUndoPoint} className="px-2 py-1 border border-graphite-border text-ash hover:text-chrome rounded-sm">
                      Undo
                    </button>
                    <button onClick={handleResetPoints} className="px-2 py-1 border border-graphite-border text-ash hover:text-chrome rounded-sm">
                      Reset
                    </button>
                    <button onClick={confirmActiveMeasurement} className="px-2 py-1 border border-emerald-700 text-emerald-300 rounded-sm">
                      Confirm
                    </button>
                    <button
                      onClick={() => setShowDebugHud((v) => !v)}
                      className={`px-2 py-1 border rounded-sm ${
                        showDebugHud ? 'border-amber-600 text-amber-200 bg-amber-950/40' : 'border-graphite-border text-ash'
                      }`}
                    >
                      Debug
                    </button>
                    <select
                      value={displayUnit}
                      onChange={(e) => setDisplayUnit(e.target.value as DisplayUnit)}
                      className="px-1.5 py-1 bg-obsidian border border-graphite-border text-chrome rounded-sm"
                    >
                      <option value="m">m</option>
                      <option value="cm">cm</option>
                      <option value="mm">mm</option>
                      <option value="ft">ft</option>
                    </select>
                  </div>
                </>
              )}

              {!cameraActive && !isFullscreenAR && (
                <div className="text-center p-6 font-mono text-xs space-y-2 max-w-md">
                  <Hand className="w-7 h-7 text-violet-muted mx-auto" />
                  <span className="text-chrome font-semibold uppercase block">
                    Dual-Hand Gesture AR Standby
                  </span>
                  <p className="text-violet-muted leading-relaxed">
                    Click <strong>Start Camera</strong> and <strong>LAUNCH GESTURE AR</strong>. Pinch with either Left (cyan) or Right (violet) hand to place 4 points A → B → C → D on the calibrated plane.
                  </p>
                </div>
              )}
            </div>

            {/* Embedded Mode Results & Controls */}
            <div className="p-3 bg-obsidian border border-graphite-border rounded-sm font-mono text-xs space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                {fourPointProgressLabel && (
                  <span className="text-cyan-300 text-[11px] font-semibold">{fourPointProgressLabel}</span>
                )}
                <div className="flex items-center gap-1.5">
                  <button
                    onClick={handleUndoPoint}
                    disabled={capturedPoints.length === 0}
                    className="px-2 py-1 border border-graphite-border disabled:opacity-40 text-ash hover:text-chrome rounded-sm text-[11px]"
                  >
                    Undo
                  </button>
                  <button
                    onClick={handleResetPoints}
                    className="px-2 py-1 border border-graphite-border text-ash hover:text-chrome rounded-sm text-[11px]"
                  >
                    Reset
                  </button>
                  {(distanceUnits || polygonAnalysis?.valid) && (
                    <button
                      onClick={confirmActiveMeasurement}
                      className="px-2.5 py-1 bg-emerald-950/70 border border-emerald-600 text-emerald-200 rounded-sm text-[11px] flex items-center gap-1"
                    >
                      <Check className="w-3 h-3" />
                      <span>Confirm</span>
                    </button>
                  )}
                </div>
              </div>

              {distanceUnits && (
                <div className="text-chrome font-bold text-sm">
                  {distanceUnits.m.toFixed(3)} m · {distanceUnits.cm.toFixed(1)} cm · {distanceUnits.mm.toFixed(0)} mm · {distanceUnits.ft.toFixed(2)} ft
                </div>
              )}

              {polygonAnalysis && (
                <div className="space-y-1.5 border-t border-graphite-border pt-2">
                  {polygonAnalysis.valid ? (
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <span className="text-chrome font-bold text-sm block">
                          Area: {formatArea(polygonAnalysis.areaM2, displayUnit)} · Perim:{' '}
                          {formatLength(polygonAnalysis.perimeterM * 1000, displayUnit)}
                        </span>
                        <span className="text-[10px] text-violet-muted">
                          Edges: {polygonAnalysis.edgeLengthsMm.map((d) => formatLength(d, displayUnit)).join(' · ')}
                          {polygonAnalysis.rectangleFit?.valid
                            ? ` · Rect: ${polygonAnalysis.rectangleFit.lengthM.toFixed(2)}m × ${polygonAnalysis.rectangleFit.widthM.toFixed(2)}m`
                            : ''}
                        </span>
                      </div>
                      <button
                        onClick={handleUseMeasuredArea}
                        className="px-3 py-1.5 bg-electric hover:bg-electric-glow text-white rounded-sm text-[11px] uppercase font-semibold"
                      >
                        USE MEASURED AREA
                      </button>
                    </div>
                  ) : (
                    <span className="text-rose-300 text-[11px]">{polygonAnalysis.reason}</span>
                  )}
                </div>
              )}

              {!isCalibratedMeasurement && capturedPoints.length >= 3 && (
                <div className="border-t border-graphite-border pt-2 flex items-center justify-between gap-2">
                  <span className="text-amber-300 text-[11px] font-semibold">
                    CALIBRATION REQUIRED FOR METRIC AREA
                  </span>
                  {imagePolygonAnalysis && !imagePolygonAnalysis.valid && (
                    <span className="text-rose-300 text-[10px]">{imagePolygonAnalysis.reason}</span>
                  )}
                </div>
              )}

              {showDebugHud && !isFullscreenAR && (
                <div
                  data-testid="spatial-debug-hud"
                  className="p-2.5 bg-[#08080C] border border-amber-700/70 rounded-sm text-[10px] grid grid-cols-2 sm:grid-cols-3 gap-x-3 gap-y-1 text-ash"
                >
                  <div>Hands: <span className="text-chrome">{debugInfo.detectedHands}</span></div>
                  <div>Left: <span className="text-cyan-300">{debugInfo.leftGesture}</span> ({debugInfo.leftPinchEvent})</div>
                  <div>Right: <span className="text-violet-300">{debugInfo.rightGesture}</span> ({debugInfo.rightPinchEvent})</div>
                  <div>L Tip: <span className="text-chrome">{debugInfo.leftTip}</span></div>
                  <div>R Tip: <span className="text-chrome">{debugInfo.rightTip}</span></div>
                  <div>Calib: <span className={debugInfo.calibrationValid ? 'text-emerald-300' : 'text-amber-300'}>{debugInfo.calibrationValid ? 'VALID' : 'UNCALIBRATED'}</span></div>
                  <div>Points: <span className="text-chrome">{capturedPoints.length}</span></div>
                  <div className="col-span-2">Last Capture: <span className="text-emerald-300">{debugInfo.lastCaptureEvent}</span></div>
                  {debugInfo.rejectedReason && (
                    <div className="col-span-full text-rose-300">Rejected: {debugInfo.rejectedReason}</div>
                  )}
                </div>
              )}

              <div className="text-[10px] text-violet-muted border-t border-graphite-border pt-1.5 flex flex-wrap gap-x-4 gap-y-1">
                <span><strong className="text-cyan-300">Left:</strong> Cyan</span>
                <span><strong className="text-violet-300">Right:</strong> Violet</span>
                <span><strong>Pinch:</strong> Place Point</span>
                <span><strong>Open Palm (0.5s):</strong> Confirm</span>
                <span><strong>Fist (0.8s):</strong> Reset</span>
                <span>{handDelegate !== 'NONE' ? `Delegate: ${handDelegate}` : ''}</span>
                {reprojErrorPx !== null && (
                  <span>Calib Err: {reprojErrorPx.toFixed(2)} px</span>
                )}
              </div>
            </div>

            {history.length > 0 && (
              <div className="p-3 bg-obsidian border border-graphite-border rounded-sm font-mono text-[11px] space-y-1.5">
                <span className="text-[10px] text-violet-muted uppercase block">
                  Confirmed Measurements
                </span>
                <div className="space-y-1 max-h-28 overflow-y-auto">
                  {history.map((item) => (
                    <div
                      key={item.id}
                      className="flex flex-wrap items-center justify-between gap-2 bg-obsidian-surface border border-graphite-border px-2 py-1 rounded-sm"
                    >
                      <span className="text-chrome">[{item.mode.toUpperCase()}] {item.label}</span>
                      <div className="flex items-center gap-1">
                        {item.areaM2 !== undefined && (
                          <button
                            onClick={() => setOverrideFloorAreaM2(item.areaM2!)}
                            className="px-1.5 py-0.5 bg-electric text-white rounded-sm text-[10px]"
                          >
                            USE MEASURED AREA
                          </button>
                        )}
                        {item.lengthM !== undefined && (
                          <button
                            onClick={() =>
                              setRoom((r) => ({ ...r, lengthM: item.lengthM!, lengthSource: 'CAMERA' }))
                            }
                            className="px-1.5 py-0.5 bg-electric/20 border border-electric text-chrome rounded-sm text-[10px]"
                          >
                            → Length
                          </button>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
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
                  setOverrideFloorAreaM2(null);
                  setMaterialCategory('tiles');
                }}
                className="px-2.5 py-1 bg-graphite hover:bg-graphite-light border border-graphite-border text-chrome rounded-sm text-[10px] uppercase"
              >
                Load Demo Preset (5×4×3m)
              </button>
            </div>

            {overrideFloorAreaM2 !== null && (
              <div className="p-2 bg-electric/15 border border-electric rounded-sm flex items-center justify-between text-[11px]">
                <span className="text-chrome">
                  Using Measured Polygon Area: <strong>{overrideFloorAreaM2.toFixed(3)} m²</strong>
                </span>
                <button
                  onClick={() => setOverrideFloorAreaM2(null)}
                  className="text-ash hover:text-chrome underline text-[10px]"
                >
                  Clear Override
                </button>
              </div>
            )}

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
                  onChange={(e) => {
                    setOverrideFloorAreaM2(null);
                    setRoom((r) => ({
                      ...r,
                      lengthM: Math.max(0.1, Number(e.target.value) || 0),
                      lengthSource: 'MANUAL',
                    }));
                  }}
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
                  onChange={(e) => {
                    setOverrideFloorAreaM2(null);
                    setRoom((r) => ({
                      ...r,
                      widthM: Math.max(0.1, Number(e.target.value) || 0),
                      widthSource: 'MANUAL',
                    }));
                  }}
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
                  <span className="text-violet-muted">Est. ${tileEstimate.estimatedCost.toFixed(2)}</span>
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
                  <span>Net Wall: <strong>{paintEstimate.netWallAreaM2.toFixed(2)} m²</strong></span>
                  <span>Required: <strong>{paintEstimate.requiredLitres.toFixed(2)} L</strong></span>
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
                  <span>Volume: <strong>{concreteEstimate.volumeM3.toFixed(3)} m³</strong></span>
                  <span>Est. Cost: <strong>${concreteEstimate.estimatedCost.toFixed(2)}</strong></span>
                </div>
              </div>
            )}

            {/* Supplier MILP Optimization */}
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

      {/* BOTTOM WORKSPACE */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <FloorPlan2D room={room} tileSpec={tileSpec} showTileGrid={materialCategory === 'tiles'} />
        <Room3DPreview room={room} />
        <div className="bg-obsidian border border-graphite-border rounded-sm p-4 font-mono text-xs flex flex-col justify-between space-y-3">
          <div className="space-y-2">
            <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-chrome font-semibold">
              <Layers className="w-3.5 h-3.5 text-electric" />
              <span>Preliminary Material Summary</span>
            </div>
            <div className="space-y-1.5 text-[11px]">
              <div className="flex justify-between">
                <span className="text-violet-muted">
                  Floor Area {overrideFloorAreaM2 !== null ? '(Measured Polygon)' : ''}
                </span>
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
