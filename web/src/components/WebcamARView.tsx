import React, { useCallback, useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import ARToolkitPackage from '@ar-js-org/artoolkit5-js';
import {
  Camera,
  CameraOff,
  Download,
  Printer,
  RotateCcw,
  AlertCircle,
  CheckCircle2,
  ScanLine,
} from 'lucide-react';
import { evaluateQuadraticObjective, type QPSurfaceParams } from '../utils/xrCapabilities';

const { ARController } = ARToolkitPackage;

export type MarkerTrackingStatus =
  | 'IDLE'
  | 'SEARCHING FOR MARKER'
  | 'MARKER DETECTED'
  | 'TRACKING LOST';

interface WebcamARViewProps {
  params: QPSurfaceParams;
  webcamSupported: boolean;
}

export const WebcamARView: React.FC<WebcamARViewProps> = ({ params, webcamSupported }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasHostRef = useRef<HTMLDivElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animIdRef = useRef<number | null>(null);
  const arControllerRef = useRef<any>(null);
  const markerRootRef = useRef<THREE.Group | null>(null);
  const hadDetectionRef = useRef<boolean>(false);

  const [cameraActive, setCameraActive] = useState(false);
  const [trackingStatus, setTrackingStatus] = useState<MarkerTrackingStatus>('IDLE');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [isStarting, setIsStarting] = useState(false);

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
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    if (canvasHostRef.current) {
      canvasHostRef.current.innerHTML = '';
    }

    markerRootRef.current = null;
    hadDetectionRef.current = false;
    setCameraActive(false);
    setTrackingStatus('IDLE');
  }, []);

  // Ensure camera tracks are always released on unmount or leaving XR Lab
  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  const buildQPMarkerGroup = useCallback((qp: QPSurfaceParams): THREE.Group => {
    const root = new THREE.Group();
    root.matrixAutoUpdate = false;
    root.visible = false;

    // Scale 7x7 domain to ~1.0 marker unit
    const scaleGroup = new THREE.Group();
    scaleGroup.scale.set(0.22, 0.22, 0.22);
    // Rotate so paraboloid rises perpendicular to the flat Hiro marker plane (+Z in ARToolKit)
    scaleGroup.rotation.x = Math.PI / 2;

    const segments = 36;
    const range = 3.5;
    const geom = new THREE.PlaneGeometry(range * 2, range * 2, segments, segments);
    geom.rotateX(-Math.PI / 2);

    const posAttr = geom.attributes.position;
    for (let i = 0; i < posAttr.count; i++) {
      const x1 = posAttr.getX(i);
      const x2 = posAttr.getZ(i);
      const zVal = evaluateQuadraticObjective(qp.Q, qp.c, x1, x2);
      posAttr.setY(i, zVal * 0.25 + 1.5);
    }
    geom.computeVertexNormals();

    const surfaceMat = new THREE.MeshStandardMaterial({
      color: 0x1e1f30,
      roughness: 0.35,
      metalness: 0.8,
      transparent: true,
      opacity: 0.88,
      side: THREE.DoubleSide,
    });
    const surfaceMesh = new THREE.Mesh(geom, surfaceMat);
    scaleGroup.add(surfaceMesh);

    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x2514ed,
      wireframe: true,
      transparent: true,
      opacity: 0.55,
    });
    const wireMesh = new THREE.Mesh(geom, wireMat);
    scaleGroup.add(wireMesh);

    if (qp.optX1 !== undefined && qp.optX2 !== undefined) {
      const yVal =
        (qp.optObj ?? evaluateQuadraticObjective(qp.Q, qp.c, qp.optX1, qp.optX2)) * 0.25 + 1.5;
      const sphereGeom = new THREE.SphereGeometry(0.24, 16, 16);
      const sphereMat = new THREE.MeshStandardMaterial({
        color: 0xe7e8ef,
        emissive: 0x2514ed,
        emissiveIntensity: 0.7,
      });
      const optSphere = new THREE.Mesh(sphereGeom, sphereMat);
      optSphere.position.set(qp.optX1, yVal, qp.optX2);
      scaleGroup.add(optSphere);
    }

    root.add(scaleGroup);
    return root;
  }, []);

  const startCamera = async () => {
    setCameraError(null);
    if (!webcamSupported) {
      setCameraError('Webcam API (navigator.mediaDevices.getUserMedia) is unavailable in this browser.');
      return;
    }

    setIsStarting(true);
    stopCamera();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'environment',
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
        audio: false,
      });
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

      // Initialize ARToolKit5 locally using bundled calibration file
      const arController = await ARController.initWithDimensions(vw, vh, '/ar/camera_para.dat');
      arControllerRef.current = arController;

      const hiroMarkerId = await arController.loadMarker('/ar/patt.hiro');

      // Isolated Three.js WebGLRenderer (separate from React Three Fiber)
      const host = canvasHostRef.current;
      if (!host) {
        stopCamera();
        return;
      }

      const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.setSize(host.clientWidth || vw, host.clientHeight || vh);
      renderer.domElement.style.width = '100%';
      renderer.domElement.style.height = '100%';
      renderer.domElement.style.position = 'absolute';
      renderer.domElement.style.inset = '0';
      renderer.domElement.style.pointerEvents = 'none';
      host.innerHTML = '';
      host.appendChild(renderer.domElement);

      const scene = new THREE.Scene();
      const camera = new THREE.Camera();
      camera.projectionMatrix.fromArray(arController.getCameraMatrix());
      scene.add(camera);

      const ambient = new THREE.AmbientLight(0xffffff, 1.0);
      scene.add(ambient);
      const dir1 = new THREE.DirectionalLight(0x2514ed, 1.8);
      dir1.position.set(5, 10, 5);
      scene.add(dir1);
      const dir2 = new THREE.DirectionalLight(0xe7e8ef, 1.2);
      dir2.position.set(-5, 6, -5);
      scene.add(dir2);

      const markerRoot = buildQPMarkerGroup(params);
      markerRootRef.current = markerRoot;
      scene.add(markerRoot);

      let frameMarkerDetected = false;
      arController.addEventListener('getMarker', (ev: any) => {
        const marker = ev?.data?.marker;
        if (marker && marker.idPatt === hiroMarkerId && ev?.data?.matrixGL_RH) {
          frameMarkerDetected = true;
          markerRoot.matrix.fromArray(ev.data.matrixGL_RH);
          markerRoot.matrixWorldNeedsUpdate = true;
        }
      });

      setCameraActive(true);
      setTrackingStatus('SEARCHING FOR MARKER');

      const tick = () => {
        animIdRef.current = requestAnimationFrame(tick);
        if (video.readyState >= video.HAVE_CURRENT_DATA) {
          frameMarkerDetected = false;
          try {
            arController.process(video);
          } catch {
            // Ignore transient frame decode issues
          }

          if (frameMarkerDetected) {
            hadDetectionRef.current = true;
            markerRoot.visible = true;
            setTrackingStatus('MARKER DETECTED');
          } else {
            markerRoot.visible = false;
            setTrackingStatus(hadDetectionRef.current ? 'TRACKING LOST' : 'SEARCHING FOR MARKER');
          }
        }
        renderer.render(scene, camera);
      };
      tick();
    } catch (err: any) {
      stopCamera();
      setCameraError(
        err?.message || 'Camera permission denied or webcam hardware could not be initialized.'
      );
    } finally {
      setIsStarting(false);
    }
  };

  const handleReset = () => {
    hadDetectionRef.current = false;
    if (markerRootRef.current) {
      markerRootRef.current.visible = false;
    }
    setTrackingStatus(cameraActive ? 'SEARCHING FOR MARKER' : 'IDLE');
    setCameraError(null);
  };

  const handlePrintMarker = () => {
    const win = window.open('/ar/hiro.png', '_blank', 'noopener,noreferrer');
    if (win) {
      win.focus();
    }
  };

  return (
    <div className="space-y-4">
      {/* Webcam Controls & Status Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 p-4 bg-obsidian-surface border border-graphite-border rounded-sm">
        <div className="flex flex-wrap items-center gap-2">
          {!cameraActive ? (
            <button
              onClick={startCamera}
              disabled={!webcamSupported || isStarting}
              className="px-4 py-2 bg-electric hover:bg-electric-glow disabled:opacity-40 disabled:cursor-not-allowed text-white font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 transition-colors"
            >
              <Camera className="w-3.5 h-3.5" />
              <span>{isStarting ? 'Starting Camera...' : 'Start Camera'}</span>
            </button>
          ) : (
            <button
              onClick={stopCamera}
              className="px-4 py-2 bg-rose-700 hover:bg-rose-600 text-white font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 transition-colors"
            >
              <CameraOff className="w-3.5 h-3.5" />
              <span>Stop Camera</span>
            </button>
          )}

          <button
            onClick={handleReset}
            className="px-3.5 py-2 border border-graphite-border hover:border-steel text-ash hover:text-chrome font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-1.5 transition-colors"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Reset</span>
          </button>
        </div>

        {/* Live Tracking Status Pills */}
        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          {cameraActive && (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-emerald-950/60 border border-emerald-700 text-emerald-300 uppercase tracking-wider">
              <CheckCircle2 className="w-3.5 h-3.5" />
              CAMERA ACTIVE
            </span>
          )}
          {trackingStatus !== 'IDLE' && (
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 border uppercase tracking-wider ${
                trackingStatus === 'MARKER DETECTED'
                  ? 'bg-electric/25 border-electric text-chrome'
                  : trackingStatus === 'TRACKING LOST'
                  ? 'bg-rose-950/50 border-rose-700 text-rose-300'
                  : 'bg-amber-950/40 border-amber-800 text-amber-300'
              }`}
            >
              <ScanLine className="w-3.5 h-3.5" />
              {trackingStatus}
            </span>
          )}
        </div>
      </div>

      {cameraError && (
        <div className="p-3 bg-rose-950/30 border border-rose-800 rounded-sm text-xs font-mono text-rose-200 flex items-center gap-2">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <span>{cameraError}</span>
        </div>
      )}

      {/* Main Webcam AR Viewport + Printable Hiro Marker Card */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        <div className="lg:col-span-3 bg-obsidian-surface border border-graphite-border rounded-sm overflow-hidden">
          <div className="px-4 py-2.5 border-b border-graphite-border flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-violet-muted">
            <span>Local ARToolKit5 Hiro Marker Tracking (100% On-Device)</span>
            {params.optObj !== undefined && (
              <span className="text-chrome font-semibold">
                Optimal Z* = {Number(params.optObj).toFixed(4)}
                {params.optX1 !== undefined && params.optX2 !== undefined
                  ? ` at (${params.optX1.toFixed(2)}, ${params.optX2.toFixed(2)})`
                  : ''}
              </span>
            )}
          </div>

          <div className="relative h-[460px] w-full bg-obsidian flex items-center justify-center overflow-hidden">
            <video
              ref={videoRef}
              playsInline
              muted
              className={`w-full h-full object-cover ${cameraActive ? 'block' : 'hidden'}`}
            />
            <div ref={canvasHostRef} className="absolute inset-0 pointer-events-none" />
            {!cameraActive && (
              <div className="text-center p-6 font-mono text-xs space-y-2 max-w-md">
                <Camera className="w-8 h-8 text-violet-muted mx-auto" />
                <span className="text-chrome font-semibold uppercase tracking-wider block">
                  Webcam AR Standby
                </span>
                <p className="text-violet-muted leading-relaxed">
                  Click <strong>Start Camera</strong> and point your laptop webcam at a printed or
                  phone-displayed Hiro marker to anchor the 3D Convex QP surface in real time.
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Printable / Downloadable Hiro Marker Panel */}
        <div className="p-4 bg-obsidian-surface border border-graphite-border rounded-sm flex flex-col justify-between space-y-4 font-mono text-xs">
          <div className="space-y-2">
            <span className="text-[11px] font-semibold text-chrome uppercase tracking-wider block">
              Standard Hiro Marker
            </span>
            <p className="text-[11px] text-violet-muted leading-relaxed">
              {params.isDemoPreset
                ? 'Anchored Model: Demonstration Preset (Portfolio QP).'
                : 'Anchored Model: Live Solver QP Result.'}{' '}
              Download or print this bundled marker; keep all 4 black borders visible to the webcam.
            </p>
            <div className="bg-white p-3 rounded-sm flex items-center justify-center">
              <img
                src="/ar/hiro.png"
                alt="Printable Hiro AR Marker"
                className="w-40 h-40 object-contain"
              />
            </div>
          </div>

          <div className="space-y-2">
            <a
              href="/ar/hiro.png"
              download="vortex-hiro-marker.png"
              className="w-full px-3 py-2 bg-graphite hover:bg-graphite-light border border-graphite-border text-chrome rounded-sm flex items-center justify-center gap-2 transition-colors uppercase text-[11px]"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download Hiro Marker</span>
            </a>
            <button
              onClick={handlePrintMarker}
              className="w-full px-3 py-2 border border-graphite-border hover:border-steel text-ash hover:text-chrome rounded-sm flex items-center justify-center gap-2 transition-colors uppercase text-[11px]"
            >
              <Printer className="w-3.5 h-3.5" />
              <span>Open Printable View</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
