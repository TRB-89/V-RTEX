import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import {
  createXRStore,
  XR,
  useXR,
  useXRHitTest,
  XRDomOverlay,
} from '@react-three/xr';
import * as THREE from 'three';
import { Eye, RotateCcw, Smartphone, Glasses, AlertCircle, CheckCircle2, LogOut, Camera } from 'lucide-react';
import type { ProblemFormulation, SolverResult } from '../types/solver';
import { WebGLErrorBoundary } from './WebGLErrorBoundary';
import { WebcamARView } from './WebcamARView';
import {
  detectXRCapabilities,
  detectWebcamARAvailability,
  evaluateQuadraticObjective,
  type XRCapabilityReport,
  type QPSurfaceParams,
} from '../utils/xrCapabilities';

interface XRLabProps {
  formulation: ProblemFormulation | null;
  activeResult: SolverResult | null;
  reducedMotion?: boolean;
}

const DEMO_QP_PARAMS: QPSurfaceParams = {
  Q: [
    [2.0, 0.0],
    [0.0, 2.0],
  ],
  c: [-2.0, -5.0],
  optX1: 1.0,
  optX2: 2.5,
  optObj: -7.25,
  isDemoPreset: true,
  label: 'Demonstration Preset: Constrained Portfolio QP (Z* = -7.25 at (1.0, 2.5))',
};

const xrStore = createXRStore();
const hitMatrixHelper = new THREE.Matrix4();

interface QPMeshProps {
  params: QPSurfaceParams;
  position: [number, number, number];
  scale: number;
}

const QPMathematicalSurfaceMesh: React.FC<QPMeshProps> = ({ params, position, scale }) => {
  const { geometry, optPosition } = useMemo(() => {
    const segments = 40;
    const range = 3.5;
    const geom = new THREE.PlaneGeometry(range * 2, range * 2, segments, segments);
    geom.rotateX(-Math.PI / 2);

    const posAttr = geom.attributes.position;
    for (let i = 0; i < posAttr.count; i++) {
      const x1 = posAttr.getX(i);
      const x2 = posAttr.getZ(i);
      const zVal = evaluateQuadraticObjective(params.Q, params.c, x1, x2);
      posAttr.setY(i, zVal * 0.25 + 1.5);
    }
    geom.computeVertexNormals();

    let optPos: [number, number, number] | null = null;
    if (params.optX1 !== undefined && params.optX2 !== undefined) {
      const yVal =
        (params.optObj ?? evaluateQuadraticObjective(params.Q, params.c, params.optX1, params.optX2)) *
          0.25 +
        1.5;
      optPos = [params.optX1, yVal, params.optX2];
    }

    return { geometry: geom, optPosition: optPos };
  }, [params]);

  useEffect(() => {
    return () => {
      geometry.dispose();
    };
  }, [geometry]);

  return (
    <group position={position} scale={[scale, scale, scale]}>
      <gridHelper args={[10, 20, 0x2514ed, 0x282936]} position={[0, -0.05, 0]} />
      <mesh geometry={geometry}>
        <meshStandardMaterial
          color="#1E1F30"
          roughness={0.35}
          metalness={0.8}
          side={THREE.DoubleSide}
        />
      </mesh>
      <mesh geometry={geometry}>
        <meshBasicMaterial color="#2514ED" wireframe transparent opacity={0.35} />
      </mesh>
      {optPosition && (
        <mesh position={optPosition}>
          <sphereGeometry args={[0.2, 16, 16]} />
          <meshStandardMaterial color="#E7E8EF" emissive="#2514ED" emissiveIntensity={0.6} />
        </mesh>
      )}
    </group>
  );
};

interface XRSceneContentProps {
  params: QPSurfaceParams;
  placedPosition: [number, number, number] | null;
  onPlaceSurface: (pos: [number, number, number]) => void;
  onSessionChange: (mode: XRSessionMode | null) => void;
  onReset: () => void;
  reducedMotion?: boolean;
}

const XRSceneContent: React.FC<XRSceneContentProps> = ({
  params,
  placedPosition,
  onPlaceSurface,
  onSessionChange,
  onReset,
  reducedMotion,
}) => {
  const mode = useXR((s) => s.mode);
  const session = useXR((s) => s.session);
  const reticleRef = useRef<THREE.Mesh>(null);
  const lastHitPos = useRef<THREE.Vector3 | null>(null);
  const [hasHit, setHasHit] = useState(false);

  useEffect(() => {
    onSessionChange(mode ?? null);
  }, [mode, onSessionChange]);

  const isImmersive = mode === 'immersive-ar' || mode === 'immersive-vr';
  const isAR = mode === 'immersive-ar';

  // Continuous WebXR hit-test in immersive-ar mode
  useXRHitTest(
    isAR
      ? (results, getWorldMatrix) => {
          if (results.length === 0) {
            setHasHit(false);
            return;
          }
          getWorldMatrix(hitMatrixHelper, results[0]);
          const pos = new THREE.Vector3().setFromMatrixPosition(hitMatrixHelper);
          lastHitPos.current = pos;
          setHasHit(true);
          if (reticleRef.current) {
            reticleRef.current.position.copy(pos);
            reticleRef.current.visible = true;
          }
        }
      : undefined,
    'viewer',
    ['plane', 'mesh', 'point']
  );

  // Subtle idle rotation only in desktop preview (disabled during XR sessions)
  const desktopGroupRef = useRef<THREE.Group>(null);
  useFrame((_, delta) => {
    if (!isImmersive && !reducedMotion && desktopGroupRef.current) {
      desktopGroupRef.current.rotation.y += delta * 0.15;
    }
  });

  const handlePlaceAtReticle = () => {
    if (lastHitPos.current) {
      onPlaceSurface([lastHitPos.current.x, lastHitPos.current.y, lastHitPos.current.z]);
    } else {
      // Fallback placement 1.2m in front of viewer at tabletop height if hit-test not yet locked
      onPlaceSurface([0, -0.35, -1.2]);
    }
  };

  // Scale: 0.12m per unit in AR/VR (~0.84m tabletop width), 1.0 in desktop preview
  const surfaceScale = isImmersive ? 0.12 : 1.0;
  const surfacePosition: [number, number, number] = isAR
    ? placedPosition ?? [0, -0.35, -1.2]
    : mode === 'immersive-vr'
    ? [0, 0.8, -1.6]
    : [0, -1.0, 0];

  return (
    <>
      <ambientLight intensity={0.9} color="#D0D2D8" />
      <directionalLight position={[5, 10, 5]} intensity={1.9} color="#2514ED" />
      <directionalLight position={[-5, 6, -5]} intensity={1.1} color="#E7E8EF" />

      {/* Disable desktop OrbitControls during immersive XR sessions */}
      {!isImmersive && (
        <OrbitControls enablePan={false} minDistance={4} maxDistance={16} />
      )}

      {/* Placement reticle shown during immersive-ar */}
      {isAR && (
        <mesh
          ref={reticleRef}
          rotation={[-Math.PI / 2, 0, 0]}
          visible={hasHit}
          onClick={handlePlaceAtReticle}
        >
          <ringGeometry args={[0.08, 0.11, 32]} />
          <meshBasicMaterial color="#2514ED" side={THREE.DoubleSide} />
        </mesh>
      )}

      {/* Mathematical Surface */}
      <group ref={desktopGroupRef}>
        {(!isAR || placedPosition !== null) && (
          <QPMathematicalSurfaceMesh
            params={params}
            position={surfacePosition}
            scale={surfaceScale}
          />
        )}
      </group>

      {/* In-AR DOM Overlay controls */}
      {isAR && (
        <XRDomOverlay>
          <div className="fixed bottom-6 left-1/2 -translate-x-1/2 flex items-center gap-2 bg-[#08080C]/90 border border-steel/50 px-4 py-2.5 rounded-sm font-mono text-xs text-chrome pointer-events-auto">
            <button
              onClick={handlePlaceAtReticle}
              className="px-3 py-1.5 bg-electric hover:bg-electric-glow text-white rounded-sm uppercase tracking-wider"
            >
              {placedPosition ? 'Move Surface' : 'Place Surface'}
            </button>
            <button
              onClick={onReset}
              className="px-3 py-1.5 border border-steel/60 text-silver rounded-sm uppercase tracking-wider"
            >
              Reset
            </button>
            <button
              onClick={() => session?.end()}
              className="px-3 py-1.5 border border-rose-700 text-rose-300 rounded-sm uppercase tracking-wider"
            >
              Exit AR
            </button>
          </div>
        </XRDomOverlay>
      )}
    </>
  );
};

export const XRLab: React.FC<XRLabProps> = ({
  formulation,
  activeResult,
  reducedMotion = false,
}) => {
  const [xrReport, setXrReport] = useState<XRCapabilityReport>({
    navigatorXrAvailable: false,
    arSupported: false,
    vrSupported: false,
    webcamArSupported: detectWebcamARAvailability(),
    status: 'checking',
  });
  const [viewMode, setViewMode] = useState<'spatial' | 'webcam'>('spatial');
  const [sessionMode, setSessionMode] = useState<XRSessionMode | null>(null);
  const [placedPosition, setPlacedPosition] = useState<[number, number, number] | null>(null);
  const [xrError, setXrError] = useState<string | null>(null);
  const [hasWebGL, setHasWebGL] = useState(true);

  useEffect(() => {
    try {
      const canvas = document.createElement('canvas');
      const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
      if (!gl) setHasWebGL(false);
    } catch {
      setHasWebGL(false);
    }
    detectXRCapabilities().then(setXrReport);
  }, []);

  // Use live 2-variable QP formulation/result when available, else demo preset
  const qpParams: QPSurfaceParams = useMemo(() => {
    const isTwoVarQP =
      formulation?.solverType === 'QP' &&
      formulation.c?.length === 2 &&
      Array.isArray(formulation.Q) &&
      formulation.Q.length === 2;

    if (isTwoVarQP && formulation.Q) {
      const hasSol = activeResult?.variable_values && activeResult.variable_values.length >= 2;
      return {
        Q: formulation.Q,
        c: formulation.c,
        optX1: hasSol ? activeResult!.variable_values![0] : undefined,
        optX2: hasSol ? activeResult!.variable_values![1] : undefined,
        optObj: activeResult?.objective_value ?? undefined,
        isDemoPreset: false,
        label: hasSol
          ? `Live Solver Result: Z* = ${Number(activeResult!.objective_value).toFixed(4)} at (${activeResult!.variable_values![0].toFixed(2)}, ${activeResult!.variable_values![1].toFixed(2)})`
          : 'Live 2-Variable QP Formulation (Unsolved)',
      };
    }

    return DEMO_QP_PARAMS;
  }, [formulation, activeResult]);

  const handleEnterAR = async () => {
    setXrError(null);
    if (!xrReport.arSupported) {
      setXrError('immersive-ar is not supported on this device or browser.');
      return;
    }
    try {
      await xrStore.enterAR();
    } catch (err: any) {
      setXrError(err?.message || 'AR session request was rejected or failed to initialize.');
    }
  };

  const handleEnterVR = async () => {
    setXrError(null);
    if (!xrReport.vrSupported) {
      setXrError('immersive-vr is not supported on this device or browser.');
      return;
    }
    try {
      await xrStore.enterVR();
    } catch (err: any) {
      setXrError(err?.message || 'VR session request was rejected or failed to initialize.');
    }
  };

  const handleExitXR = async () => {
    try {
      const session = xrStore.getState().session;
      if (session) {
        await session.end();
      }
    } catch {
      // Ignore cleanup errors
    }
  };

  const handleReset = () => {
    setPlacedPosition(null);
    setXrError(null);
  };

  const isSessionActive = sessionMode === 'immersive-ar' || sessionMode === 'immersive-vr';

  const statusBadge = () => {
    if (isSessionActive) {
      return (
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-emerald-950/60 border border-emerald-700 text-emerald-300 text-[11px] font-mono uppercase tracking-wider">
          <CheckCircle2 className="w-3.5 h-3.5" />
          XR Session Active ({sessionMode})
        </span>
      );
    }
    if (xrReport.status === 'checking') {
      return (
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 border border-steel/40 text-ash text-[11px] font-mono uppercase tracking-wider">
          Checking WebXR Hardware...
        </span>
      );
    }
    if (xrReport.status === 'xr_unavailable') {
      return (
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-amber-950/40 border border-amber-800/70 text-amber-300 text-[11px] font-mono uppercase tracking-wider">
          <AlertCircle className="w-3.5 h-3.5" />
          XR Unavailable
        </span>
      );
    }
    return (
      <div className="flex items-center gap-2">
        {xrReport.arSupported && (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-emerald-950/60 border border-emerald-700 text-emerald-300 text-[11px] font-mono uppercase tracking-wider">
            <CheckCircle2 className="w-3.5 h-3.5" />
            AR Supported
          </span>
        )}
        {xrReport.vrSupported && (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-electric/20 border border-electric text-chrome text-[11px] font-mono uppercase tracking-wider">
            <CheckCircle2 className="w-3.5 h-3.5" />
            VR Supported
          </span>
        )}
      </div>
    );
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6 font-sans">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-graphite-border pb-5">
        <div>
          <div className="flex items-center gap-2 text-[11px] font-mono text-ash uppercase tracking-widest mb-1">
            <Eye className="w-3.5 h-3.5 text-electric" />
            <span>VØRTEX Spatial Computing Module</span>
          </div>
          <h1 className="text-2xl font-display font-bold text-silver tracking-tight">
            XR LAB — Spatial QP Optimization Surface
          </h1>
          <p className="text-xs font-mono text-violet-muted mt-1">{qpParams.label}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {statusBadge()}
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 border text-[11px] font-mono uppercase tracking-wider ${
              xrReport.webcamArSupported
                ? 'bg-emerald-950/60 border-emerald-700 text-emerald-300'
                : 'bg-amber-950/40 border-amber-800/70 text-amber-300'
            }`}
          >
            <Camera className="w-3.5 h-3.5" />
            {xrReport.webcamArSupported ? 'Webcam AR Available' : 'Webcam AR Unavailable'}
          </span>
        </div>
      </div>

      {/* Controls Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 p-4 bg-obsidian-surface border border-graphite-border rounded-sm">
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => {
              setViewMode('spatial');
              handleEnterAR();
            }}
            disabled={!xrReport.arSupported || isSessionActive}
            className="px-4 py-2 bg-electric hover:bg-electric-glow disabled:opacity-40 disabled:cursor-not-allowed text-white font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 transition-colors"
          >
            <Smartphone className="w-3.5 h-3.5" />
            <span>Enter AR</span>
          </button>

          <button
            onClick={() => {
              setViewMode('spatial');
              handleEnterVR();
            }}
            disabled={!xrReport.vrSupported || isSessionActive}
            className="px-4 py-2 border border-silver/60 hover:border-silver disabled:opacity-40 disabled:cursor-not-allowed text-silver hover:text-white font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 transition-colors"
          >
            <Glasses className="w-3.5 h-3.5" />
            <span>Enter VR</span>
          </button>

          <button
            onClick={async () => {
              if (isSessionActive) await handleExitXR();
              setViewMode((prev) => (prev === 'webcam' ? 'spatial' : 'webcam'));
            }}
            disabled={!xrReport.webcamArSupported}
            className={`px-4 py-2 font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 transition-colors border ${
              viewMode === 'webcam'
                ? 'bg-electric border-electric text-white'
                : 'border-silver/60 hover:border-silver text-silver hover:text-white'
            } disabled:opacity-40 disabled:cursor-not-allowed`}
          >
            <Camera className="w-3.5 h-3.5" />
            <span>WEBCAM AR</span>
          </button>

          {isSessionActive && (
            <button
              onClick={handleExitXR}
              className="px-4 py-2 bg-rose-700 hover:bg-rose-600 text-white font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-2 transition-colors"
            >
              <LogOut className="w-3.5 h-3.5" />
              <span>Exit XR</span>
            </button>
          )}
        </div>

        <button
          onClick={handleReset}
          className="px-3.5 py-2 border border-graphite-border hover:border-steel text-ash hover:text-chrome font-mono text-xs uppercase tracking-wider rounded-sm flex items-center gap-1.5 transition-colors"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          <span>Reset Visualization</span>
        </button>
      </div>

      {/* XR Notices / Errors */}
      {viewMode === 'spatial' && xrReport.status === 'xr_unavailable' && (
        <div className="p-3 bg-obsidian-surface border border-amber-900/50 rounded-sm text-xs font-mono text-amber-200/90 flex items-start gap-2.5">
          <AlertCircle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold text-amber-300 block">
              Desktop 3D Preview Active (XR Unavailable on this Browser/Device)
            </span>
            <span className="text-[11px] text-violet-muted">
              {xrReport.reason} Use Chrome/Edge on an ARCore-capable Android device over HTTPS for
              genuine WebXR immersive-ar hit-testing, or a WebXR headset for immersive-vr.
            </span>
          </div>
        </div>
      )}

      {xrError && (
        <div className="p-3 bg-rose-950/30 border border-rose-800 rounded-sm text-xs font-mono text-rose-200 flex items-center gap-2">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <span>{xrError}</span>
        </div>
      )}

      {viewMode === 'webcam' ? (
        <WebcamARView params={qpParams} webcamSupported={xrReport.webcamArSupported} />
      ) : (
        <div className="bg-obsidian-surface border border-graphite-border rounded-sm overflow-hidden">
          <div className="px-4 py-2.5 border-b border-graphite-border flex items-center justify-between text-[11px] font-mono text-violet-muted">
            <span>
              {isSessionActive
                ? `Immersive Session: ${sessionMode}`
                : 'Interactive Desktop 3D Preview — Drag to orbit, scroll to zoom'}
            </span>
            <span>f(x) = ½ xᵀ Q x + cᵀ x</span>
          </div>

          {!hasWebGL ? (
            <div className="h-[480px] flex flex-col items-center justify-center text-center p-6 font-mono text-xs gap-2">
              <span className="text-chrome uppercase tracking-wider font-semibold">
                WebGL / XR Viewport Unavailable
              </span>
              <span className="text-violet-muted max-w-md">
                WebGL hardware acceleration is disabled in this browser context. Solver computations remain unaffected.
              </span>
            </div>
          ) : (
            <WebGLErrorBoundary>
              <div className="h-[480px] w-full bg-obsidian">
                <Canvas camera={{ position: [6, 6, 8], fov: 45 }}>
                  <XR store={xrStore}>
                    <XRSceneContent
                      params={qpParams}
                      placedPosition={placedPosition}
                      onPlaceSurface={setPlacedPosition}
                      onSessionChange={setSessionMode}
                      onReset={handleReset}
                      reducedMotion={reducedMotion}
                    />
                  </XR>
                </Canvas>
              </div>
            </WebGLErrorBoundary>
          )}
        </div>
      )}
    </div>
  );
};

export default XRLab;
