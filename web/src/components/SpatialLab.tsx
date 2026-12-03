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
  RotateCcw,
  Undo2,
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
} from 'lucide-react';
import { SolverApiClient } from '../api/client';
import type { SolverResult } from '../types/solver';
import {
  applyHomography,
  computePlanarDistanceMm,
  computePlanarHomography,
  computeRectangularHomography,
  computePlanarPolygonMetrics,
  convertMmToUnits,
  normalizedLandmarkToImageCoords,
  validateRectangleCornersMm,
  type HomographyResult,
  type Point2D,
} from '../utils/spatialGeometry';
import {
  HAND_CONNECTIONS,
  GestureStateMachine,
  LandmarkSmoother,
  type GestureType,
  type HandLandmark,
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

type MeasureMode = 'distance' | 'rectangle' | 'polygon' | 'room';
type CalibrationMode = 'hiro' | 'manual_rect';
type MaterialCategory = 'tiles' | 'paint' | 'concrete';
type TrackingState = 'IDLE' | 'CALIBRATION REQUIRED' | 'TRACKING ACTIVE' | 'TRACKING LOST';
type HandTrackingState =
  | 'IDLE'
  | 'SEARCHING FOR HAND'
  | 'HAND DETECTED'
  | 'GESTURE TRACKING ACTIVE'
  | 'HAND TRACKING LOST';

interface ConfirmedMeasurement {
  id: string;
  mode: MeasureMode;
  label: string;
  lengthM?: number;
  widthM?: number;
  areaM2?: number;
  perimeterM?: number;
  timestamp: string;
}

export const SpatialLab: React.FC<SpatialLabProps> = ({ apiStatus }) => {
  // Camera & Vision refs
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animIdRef = useRef<number | null>(null);
  const arControllerRef = useRef<any>(null);
  const handLandmarkerRef = useRef<HandLandmarker | null>(null);
  const latestHomographyRef = useRef<HomographyResult | null>(null);
  const hadMarkerRef = useRef<boolean>(false);
  const hadHandRef = useRef<boolean>(false);

  // Smoothers & Gesture State Machine
  const smoother1Ref = useRef(new LandmarkSmoother(0.45));
  const smoother2Ref = useRef(new LandmarkSmoother(0.45));
  const gestureSmRef = useRef(new GestureStateMachine());

  const webcamSupported = useMemo(() => detectWebcamARAvailability(), []);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  // Calibration state
  const [calibrationMode, setCalibrationMode] = useState<CalibrationMode>('hiro');
  const [markerSizeMm, setMarkerSizeMm] = useState<number>(100);
  const [rectRefWidthMm, setRectRefWidthMm] = useState<number>(210); // A4 width
  const [rectRefHeightMm, setRectRefHeightMm] = useState<number>(297); // A4 height
  const [manualCornersPx, setManualCornersPx] = useState<Point2D[]>([]);
  const [trackingState, setTrackingState] = useState<TrackingState>('IDLE');
  const [reprojErrorPx, setReprojErrorPx] = useState<number | null>(null);

  // Hand Tracking & Gesture Toggles
  const [handTrackingEnabled, setHandTrackingEnabled] = useState<boolean>(true);
  const [gestureControlEnabled, setGestureControlEnabled] = useState<boolean>(true);
  const [showSkeleton, setShowSkeleton] = useState<boolean>(true);
  const [mirrorVideo, setMirrorVideo] = useState<boolean>(true);
  const [twoHandMode, setTwoHandMode] = useState<boolean>(false);
  const [handState, setHandState] = useState<HandTrackingState>('IDLE');
  const [handConfidence, setHandConfidence] = useState<number>(0);
  const [activeGesture, setActiveGesture] = useState<GestureType>('NONE');
  const [handDelegate, setHandDelegate] = useState<string>('NONE');

  // Refs for animation loop access without re-renders
  const handEnabledRef = useRef(handTrackingEnabled);
  const gestureEnabledRef = useRef(gestureControlEnabled);
  const showSkeletonRef = useRef(showSkeleton);
  const mirrorRef = useRef(mirrorVideo);
  const twoHandRef = useRef(twoHandMode);
  const calibModeRef = useRef(calibrationMode);
  const manualCornersRef = useRef<Point2D[]>([]);

  useEffect(() => { handEnabledRef.current = handTrackingEnabled; }, [handTrackingEnabled]);
  useEffect(() => { gestureEnabledRef.current = gestureControlEnabled; }, [gestureControlEnabled]);
  useEffect(() => { showSkeletonRef.current = showSkeleton; }, [showSkeleton]);
  useEffect(() => { mirrorRef.current = mirrorVideo; }, [mirrorVideo]);
  useEffect(() => { twoHandRef.current = twoHandMode; }, [twoHandMode]);
  useEffect(() => { calibModeRef.current = calibrationMode; }, [calibrationMode]);
  useEffect(() => { manualCornersRef.current = manualCornersPx; }, [manualCornersPx]);

  // Measurement State
  const [measureMode, setMeasureMode] = useState<MeasureMode>('distance');
  const [pointsMm, setPointsMm] = useState<Point2D[]>([]);
  const [history, setHistory] = useState<ConfirmedMeasurement[]>([]);
  const pointsMmRef = useRef<Point2D[]>([]);
  const measureModeRef = useRef<MeasureMode>('distance');
  useEffect(() => { pointsMmRef.current = pointsMm; }, [pointsMm]);
  useEffect(() => { measureModeRef.current = measureMode; }, [measureMode]);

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

  // Derived metrics for active measurement
  const distanceUnits = useMemo(() => {
    if ((measureMode !== 'distance' && measureMode !== 'room') || pointsMm.length < 2) return null;
    return convertMmToUnits(computePlanarDistanceMm(pointsMm[0], pointsMm[1]));
  }, [measureMode, pointsMm]);

  const rectangleMetrics = useMemo(() => {
    if (measureMode !== 'rectangle' || pointsMm.length !== 4) return null;
    return validateRectangleCornersMm(pointsMm);
  }, [measureMode, pointsMm]);

  const polygonMetrics = useMemo(() => {
    if (measureMode !== 'polygon' || pointsMm.length < 3) return null;
    return computePlanarPolygonMetrics(pointsMm);
  }, [measureMode, pointsMm]);

  const confirmActiveMeasurement = useCallback(() => {
    const pts = pointsMmRef.current;
    const mode = measureModeRef.current;
    if ((mode === 'distance' || mode === 'room') && pts.length >= 2) {
      const u = convertMmToUnits(computePlanarDistanceMm(pts[0], pts[1]));
      setHistory((prev) => [
        {
          id: `m-${Date.now()}`,
          mode,
          label: `${u.m.toFixed(3)} m (${u.cm.toFixed(1)} cm / ${u.ft.toFixed(2)} ft)`,
          lengthM: Number(u.m.toFixed(3)),
          timestamp: new Date().toLocaleTimeString(),
        },
        ...prev,
      ]);
    } else if (mode === 'rectangle' && pts.length === 4) {
      const r = validateRectangleCornersMm(pts);
      if (r.valid) {
        setHistory((prev) => [
          {
            id: `m-${Date.now()}`,
            mode,
            label: `${r.lengthM.toFixed(2)}m × ${r.widthM.toFixed(2)}m (${r.areaM2.toFixed(2)} m²)`,
            lengthM: Number(r.lengthM.toFixed(3)),
            widthM: Number(r.widthM.toFixed(3)),
            areaM2: Number(r.areaM2.toFixed(3)),
            perimeterM: Number(r.perimeterM.toFixed(3)),
            timestamp: new Date().toLocaleTimeString(),
          },
          ...prev,
        ]);
      }
    } else if (mode === 'polygon' && pts.length >= 3) {
      const p = computePlanarPolygonMetrics(pts);
      setHistory((prev) => [
        {
          id: `m-${Date.now()}`,
          mode,
          label: `Polygon (${pts.length} pts): ${p.areaM2.toFixed(2)} m² (Perim ${p.perimeterM.toFixed(2)} m)`,
          areaM2: Number(p.areaM2.toFixed(3)),
          perimeterM: Number(p.perimeterM.toFixed(3)),
          timestamp: new Date().toLocaleTimeString(),
        },
        ...prev,
      ]);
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
    hadHandRef.current = false;
    smoother1Ref.current.reset();
    smoother2Ref.current.reset();
    gestureSmRef.current.reset();
    setCameraActive(false);
    setTrackingState('IDLE');
    setHandState('IDLE');
    setActiveGesture('NONE');
    setHandConfidence(0);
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
          minHandDetectionConfidence: 0.55,
          minHandPresenceConfidence: 0.55,
          minTrackingConfidence: 0.55,
        });
        setHandDelegate('GPU');
        return hl;
      } catch {
        // CPU fallback if GPU WebGL delegate fails
        const hl = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: '/mediapipe/hand_landmarker.task',
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.55,
          minHandPresenceConfidence: 0.55,
          minTrackingConfidence: 0.55,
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
      handsImg: Array<{ points: Point2D[]; gesture: GestureType }>,
      cursorPts: Point2D[]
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

      // 2. Stored Calibrated Measurement Points & Dynamic Dimension Line
      if (homography?.valid && pointsMmRef.current.length > 0) {
        const imgPts = pointsMmRef.current
          .map((pm) => applyHomography(homography.planeToImage, pm))
          .filter((p): p is Point2D => p !== null);

        if (imgPts.length > 0) {
          ctx.strokeStyle = '#2514ED';
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(imgPts[0].x, imgPts[0].y);
          for (let i = 1; i < imgPts.length; i++) ctx.lineTo(imgPts[i].x, imgPts[i].y);
          if ((measureModeRef.current === 'polygon' || measureModeRef.current === 'rectangle') && imgPts.length >= 3) {
            ctx.closePath();
            ctx.fillStyle = 'rgba(37, 20, 237, 0.18)';
            ctx.fill();
          }
          ctx.stroke();

          // Floating label for 2-point distance
          if ((measureModeRef.current === 'distance' || measureModeRef.current === 'room') && imgPts.length >= 2) {
            const distMm = computePlanarDistanceMm(pointsMmRef.current[0], pointsMmRef.current[1]);
            const midX = (imgPts[0].x + imgPts[1].x) / 2;
            const midY = (imgPts[0].y + imgPts[1].y) / 2;
            const label = `${(distMm / 1000).toFixed(3)}m / ${(distMm / 10).toFixed(1)}cm`;
            ctx.fillStyle = 'rgba(8, 8, 12, 0.85)';
            ctx.fillRect(midX - 58, midY - 22, 116, 18);
            ctx.fillStyle = '#E7E8EF';
            ctx.font = '11px monospace';
            ctx.fillText(label, midX - 52, midY - 9);
          }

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

      // 3. Hand Skeleton & Index Fingertip Cursor(s)
      if (showSkeletonRef.current) {
        handsImg.forEach((hand) => {
          ctx.strokeStyle = hand.gesture === 'PINCH' ? '#34D399' : 'rgba(231, 232, 239, 0.65)';
          ctx.lineWidth = 1.5;
          HAND_CONNECTIONS.forEach(([a, b]) => {
            const pa = hand.points[a];
            const pb = hand.points[b];
            if (!pa || !pb) return;
            ctx.beginPath();
            ctx.moveTo(pa.x, pa.y);
            ctx.lineTo(pb.x, pb.y);
            ctx.stroke();
          });
          hand.points.forEach((pt, idx) => {
            ctx.fillStyle = idx === 8 || idx === 4 ? '#2514ED' : '#E7E8EF';
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, idx === 8 ? 5 : 2.5, 0, Math.PI * 2);
            ctx.fill();
          });
        });
      }

      cursorPts.forEach((cPt, idx) => {
        ctx.strokeStyle = '#34D399';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cPt.x, cPt.y, 10, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = '#34D399';
        ctx.font = '10px monospace';
        ctx.fillText(idx === 0 ? 'CURSOR' : 'CURSOR 2', cPt.x + 12, cPt.y + 4);
      });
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

      // Initialize local ARToolKit5 & MediaPipe HandLandmarker in parallel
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
      setHandState(handEnabledRef.current && handLandmarker ? 'SEARCHING FOR HAND' : 'IDLE');

      let lastVideoTime = -1;
      let lastHandRunMs = 0;

      const tick = () => {
        animIdRef.current = requestAnimationFrame(tick);
        if (video.readyState < video.HAVE_CURRENT_DATA) return;

        const nowMs = performance.now();
        let activeCorners: Point2D[] | null = null;
        let hom: HomographyResult | null = null;

        // 1. Calibration / Marker Tracking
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
          // Manual 4-corner rectangle calibration (e.g., A4 sheet)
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

        // 2. Hand Landmarker Inference (throttled ~30fps on new video frames)
        const handsImg: Array<{ points: Point2D[]; gesture: GestureType }> = [];
        const cursors: Point2D[] = [];

        if (
          handEnabledRef.current &&
          handLandmarkerRef.current &&
          video.currentTime !== lastVideoTime &&
          nowMs - lastHandRunMs >= 30
        ) {
          lastVideoTime = video.currentTime;
          lastHandRunMs = nowMs;

          try {
            const res = handLandmarkerRef.current.detectForVideo(video, nowMs);
            if (res.landmarks && res.landmarks.length > 0) {
              hadHandRef.current = true;
              const conf = res.handednesses?.[0]?.[0]?.score ?? 0.9;
              setHandConfidence(conf);

              const smoothed0 = smoother1Ref.current.smooth(res.landmarks[0] as HandLandmark[]);
              const imgPts0 = smoothed0.map((lm) =>
                normalizedLandmarkToImageCoords(lm, vw, vh, mirrorRef.current)
              );

              const ev0 = gestureSmRef.current.update(smoothed0, nowMs);
              setActiveGesture(ev0.gesture);
              setHandState(gestureEnabledRef.current ? 'GESTURE TRACKING ACTIVE' : 'HAND DETECTED');
              handsImg.push({ points: imgPts0, gesture: ev0.gesture });

              const tip0 = imgPts0[8];
              if (tip0) cursors.push(tip0);

              // Two-Hand Mode: simultaneous 2-fingertip live measurement
              if (twoHandRef.current && res.landmarks.length >= 2 && hom?.valid) {
                const smoothed1 = smoother2Ref.current.smooth(res.landmarks[1] as HandLandmark[]);
                const imgPts1 = smoothed1.map((lm) =>
                  normalizedLandmarkToImageCoords(lm, vw, vh, mirrorRef.current)
                );
                handsImg.push({ points: imgPts1, gesture: 'INDEX_POINTING' });
                const tip1 = imgPts1[8];
                if (tip0 && tip1) {
                  cursors.push(tip1);
                  const p0 = applyHomography(hom.imageToPlane, tip0);
                  const p1 = applyHomography(hom.imageToPlane, tip1);
                  if (p0 && p1) {
                    setPointsMm([p0, p1]);
                  }
                }
              } else if (gestureEnabledRef.current) {
                if (ev0.action === 'CAPTURE_POINT' && hom?.valid && tip0) {
                  const planePt = applyHomography(hom.imageToPlane, tip0);
                  if (planePt) {
                    setPointsMm((prev) => {
                      const mode = measureModeRef.current;
                      if ((mode === 'distance' || mode === 'room') && prev.length >= 2) {
                        return [planePt];
                      }
                      if (mode === 'rectangle' && prev.length >= 4) {
                        return [planePt];
                      }
                      return [...prev, planePt];
                    });
                  }
                } else if (ev0.action === 'CONFIRM_MEASUREMENT') {
                  confirmActiveMeasurement();
                } else if (ev0.action === 'RESET_MEASUREMENT') {
                  setPointsMm([]);
                }
              }
            } else {
              smoother1Ref.current.reset();
              smoother2Ref.current.reset();
              gestureSmRef.current.reset();
              setActiveGesture('NONE');
              setHandConfidence(0);
              setHandState(hadHandRef.current ? 'HAND TRACKING LOST' : 'SEARCHING FOR HAND');
            }
          } catch {
            // Ignore transient MediaPipe frame errors
          }
        }

        drawFrameOverlay(activeCorners, hom, handsImg, cursors);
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
    const u = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const v = ((e.clientY - rect.top) / rect.height) * canvas.height;

    // Manual 4-corner calibration capture
    if (calibrationMode === 'manual_rect' && manualCornersPx.length < 4) {
      setManualCornersPx((prev) => [...prev, { x: u, y: v }]);
      return;
    }

    const hom = latestHomographyRef.current;
    if (!hom?.valid) return;
    const planePt = applyHomography(hom.imageToPlane, { x: u, y: v });
    if (!planePt) return;

    if (measureMode === 'distance' || measureMode === 'room') {
      setPointsMm((prev) => (prev.length >= 2 ? [planePt] : [...prev, planePt]));
    } else if (measureMode === 'rectangle') {
      setPointsMm((prev) => (prev.length >= 4 ? [planePt] : [...prev, planePt]));
    } else {
      setPointsMm((prev) => [...prev, planePt]);
    }
  };

  // Room & Material Estimator Calculations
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

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6 font-sans">
      {/* Header & Status Badges */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-graphite-border pb-5">
        <div>
          <div className="flex items-center gap-2 text-[11px] font-mono text-ash uppercase tracking-widest mb-1">
            <Hand className="w-3.5 h-3.5 text-electric" />
            <span>VØRTEX Spatial · Gesture-Controlled AR Measurement &amp; Construction MILP</span>
          </div>
          <h1 className="text-2xl font-display font-bold text-silver tracking-tight">
            SPATIAL LAB — Hands-Free AR Measurement &amp; Estimator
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

          {handTrackingEnabled && (
            <span
              className={`px-2 py-1 border ${
                handState === 'GESTURE TRACKING ACTIVE' || handState === 'HAND DETECTED'
                  ? 'bg-emerald-950/60 border-emerald-700 text-emerald-300'
                  : handState === 'HAND TRACKING LOST'
                  ? 'bg-rose-950/50 border-rose-700 text-rose-300'
                  : 'border-steel/40 text-ash'
              }`}
            >
              {handState === 'IDLE' ? 'SEARCHING FOR HAND' : handState}
              {handConfidence > 0 ? ` (${(handConfidence * 100).toFixed(0)}%)` : ''}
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
        {/* LEFT WORKSPACE: Webcam + Hand Gestures + Planar Calibration */}
        <div className="xl:col-span-7 space-y-4">
          <div className="p-4 bg-obsidian-surface border border-graphite-border rounded-sm space-y-3">
            {/* Camera & Measurement Mode Controls */}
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
                  onClick={() => setPointsMm((prev) => prev.slice(0, -1))}
                  disabled={pointsMm.length === 0}
                  className="px-2.5 py-2 border border-graphite-border hover:border-steel disabled:opacity-40 text-ash hover:text-chrome font-mono text-xs uppercase rounded-sm flex items-center gap-1"
                >
                  <Undo2 className="w-3.5 h-3.5" />
                  <span>Undo</span>
                </button>

                <button
                  onClick={() => setPointsMm([])}
                  className="px-2.5 py-2 border border-graphite-border hover:border-steel text-ash hover:text-chrome font-mono text-xs uppercase rounded-sm flex items-center gap-1"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>Reset</span>
                </button>
              </div>

              {/* 4 Measurement Modes */}
              <div className="flex flex-wrap items-center gap-1 font-mono text-[11px]">
                {([
                  { id: 'distance', label: 'Distance', icon: Ruler },
                  { id: 'rectangle', label: 'Rectangle', icon: Square },
                  { id: 'polygon', label: 'Polygon', icon: Pentagon },
                  { id: 'room', label: 'Room', icon: Home },
                ] as const).map((m) => {
                  const Icon = m.icon;
                  return (
                    <button
                      key={m.id}
                      onClick={() => {
                        setMeasureMode(m.id);
                        setPointsMm([]);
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

            {/* Hand Tracking & Gesture Controls Bar */}
            <div className="flex flex-wrap items-center gap-2 pt-1 font-mono text-[11px]">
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
                onClick={() => setMirrorVideo((v) => !v)}
                className="px-2.5 py-1 border border-graphite-border text-ash hover:text-chrome rounded-sm flex items-center gap-1"
              >
                <FlipHorizontal2 className="w-3 h-3" />
                <span>Mirror: {mirrorVideo ? 'ON' : 'OFF'}</span>
              </button>

              <button
                onClick={() => setTwoHandMode((v) => !v)}
                className={`px-2.5 py-1 border rounded-sm ${
                  twoHandMode ? 'border-electric bg-electric/20 text-chrome' : 'border-graphite-border text-ash'
                }`}
              >
                Two-Hand Mode: {twoHandMode ? 'ON' : 'OFF'}
              </button>
            </div>

            {/* Calibration Mode Selector */}
            <div className="grid grid-cols-1 sm:grid-cols-4 gap-2 font-mono text-xs pt-1">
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
                    <label className="text-[10px] text-violet-muted uppercase block mb-1">Ref W (mm)</label>
                    <input
                      type="number"
                      value={rectRefWidthMm}
                      onChange={(e) => setRectRefWidthMm(Math.max(10, Number(e.target.value) || 210))}
                      className="w-full px-2 py-1.5 bg-obsidian border border-graphite-border text-chrome rounded-sm"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-violet-muted uppercase block mb-1">Ref H (mm)</label>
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

              <div className="flex items-end gap-1">
                {calibrationMode === 'manual_rect' ? (
                  <button
                    onClick={() => setManualCornersPx([])}
                    className="w-full px-2 py-1.5 bg-graphite border border-graphite-border text-chrome rounded-sm text-[11px] uppercase"
                  >
                    Clear 4 Corners ({manualCornersPx.length}/4)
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

            {/* Video + Overlay Canvas */}
            <div className="relative h-[380px] bg-obsidian border border-graphite-border rounded-sm overflow-hidden flex items-center justify-center">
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
              {activeGesture !== 'NONE' && cameraActive && (
                <div className="absolute top-3 left-3 px-2.5 py-1 bg-[#08080C]/85 border border-electric text-[11px] font-mono text-chrome">
                  GESTURE: {activeGesture} {handDelegate !== 'NONE' ? `· ${handDelegate}` : ''}
                </div>
              )}
              {!cameraActive && (
                <div className="text-center p-6 font-mono text-xs space-y-2 max-w-md">
                  <Hand className="w-7 h-7 text-violet-muted mx-auto" />
                  <span className="text-chrome font-semibold uppercase block">
                    Hands-Free Gesture AR Standby
                  </span>
                  <p className="text-violet-muted leading-relaxed">
                    Click <strong>Start Camera</strong>. Place a Hiro marker (or click 4 corners of an A4 sheet) on the target plane, then pinch thumb + index finger to capture points.
                  </p>
                </div>
              )}
            </div>

            {/* Live Measurement Readout + Confirm + Gesture Guide */}
            <div className="p-3 bg-obsidian border border-graphite-border rounded-sm font-mono text-xs space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                {distanceUnits ? (
                  <div>
                    <span className="text-[10px] text-violet-muted uppercase block">
                      Live Planar Distance Estimate
                    </span>
                    <span className="text-chrome font-bold text-sm">
                      {distanceUnits.m.toFixed(3)} m · {distanceUnits.cm.toFixed(1)} cm ·{' '}
                      {distanceUnits.mm.toFixed(0)} mm · {distanceUnits.ft.toFixed(2)} ft
                    </span>
                  </div>
                ) : rectangleMetrics ? (
                  <div>
                    <span className="text-[10px] text-violet-muted uppercase block">
                      Rectangle Geometry ({rectangleMetrics.valid ? 'VALID' : 'INVALID'})
                    </span>
                    <span className="text-chrome font-bold text-sm">
                      {rectangleMetrics.valid
                        ? `${rectangleMetrics.lengthM.toFixed(3)}m × ${rectangleMetrics.widthM.toFixed(3)}m · Area: ${rectangleMetrics.areaM2.toFixed(3)} m²`
                        : rectangleMetrics.reason}
                    </span>
                  </div>
                ) : polygonMetrics ? (
                  <div>
                    <span className="text-[10px] text-violet-muted uppercase block">
                      Polygon Estimate ({pointsMm.length} vertices)
                    </span>
                    <span className="text-chrome font-bold text-sm">
                      Area: {polygonMetrics.areaM2.toFixed(3)} m² ({polygonMetrics.areaFt2.toFixed(2)} ft²) · Perim: {polygonMetrics.perimeterM.toFixed(3)} m
                    </span>
                  </div>
                ) : (
                  <span className="text-violet-muted text-[11px]">
                    {trackingState === 'TRACKING ACTIVE'
                      ? `Calibrated (err: ${reprojErrorPx?.toFixed(2) ?? '0.00'} px). Pinch or click to place points.`
                      : 'Calibrate plane with Hiro marker or 4-corner reference before measuring.'}
                  </span>
                )}

                {(distanceUnits || rectangleMetrics?.valid || polygonMetrics) && (
                  <button
                    onClick={confirmActiveMeasurement}
                    className="px-3 py-1.5 bg-emerald-950/70 hover:bg-emerald-900 border border-emerald-600 text-emerald-200 rounded-sm text-[11px] uppercase flex items-center gap-1"
                  >
                    <Check className="w-3.5 h-3.5" />
                    <span>Confirm</span>
                  </button>
                )}
              </div>

              <div className="text-[10px] text-violet-muted border-t border-graphite-border pt-1.5 flex flex-wrap gap-x-4 gap-y-1">
                <span><strong>Index Point:</strong> Move Cursor</span>
                <span><strong>Pinch:</strong> Capture Point</span>
                <span><strong>Open Palm (0.5s):</strong> Confirm</span>
                <span><strong>Closed Fist (0.8s):</strong> Reset</span>
              </div>
            </div>

            {/* Confirmed Measurement History */}
            {history.length > 0 && (
              <div className="p-3 bg-obsidian border border-graphite-border rounded-sm font-mono text-[11px] space-y-1.5">
                <span className="text-[10px] text-violet-muted uppercase block">
                  Confirmed Measurements (Assign to Estimator)
                </span>
                <div className="space-y-1 max-h-32 overflow-y-auto">
                  {history.map((item) => (
                    <div
                      key={item.id}
                      className="flex flex-wrap items-center justify-between gap-2 bg-obsidian-surface border border-graphite-border px-2 py-1.5 rounded-sm"
                    >
                      <span className="text-chrome">
                        [{item.mode.toUpperCase()}] {item.label}
                      </span>
                      <div className="flex items-center gap-1">
                        {item.lengthM !== undefined && (
                          <>
                            <button
                              onClick={() =>
                                setRoom((r) => ({ ...r, lengthM: item.lengthM!, lengthSource: 'CAMERA' }))
                              }
                              className="px-1.5 py-0.5 bg-electric/20 border border-electric text-chrome rounded-sm text-[10px]"
                            >
                              → Length
                            </button>
                            <button
                              onClick={() =>
                                setRoom((r) => ({ ...r, widthM: item.widthM ?? item.lengthM!, widthSource: 'CAMERA' }))
                              }
                              className="px-1.5 py-0.5 bg-electric/20 border border-electric text-chrome rounded-sm text-[10px]"
                            >
                              → Width
                            </button>
                            <button
                              onClick={() => setRoom((r) => ({ ...r, heightM: item.lengthM! }))}
                              className="px-1.5 py-0.5 border border-graphite-border text-ash hover:text-chrome rounded-sm text-[10px]"
                            >
                              → Height
                            </button>
                          </>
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
                  setMaterialCategory('tiles');
                }}
                className="px-2.5 py-1 bg-graphite hover:bg-graphite-light border border-graphite-border text-chrome rounded-sm text-[10px] uppercase"
              >
                Load Demo Preset (5×4×3m)
              </button>
            </div>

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
