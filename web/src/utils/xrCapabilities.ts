export type XRCapabilityStatus =
  | 'checking'
  | 'ar_supported'
  | 'vr_supported'
  | 'ar_vr_supported'
  | 'xr_unavailable';

export interface XRCapabilityReport {
  navigatorXrAvailable: boolean;
  arSupported: boolean;
  vrSupported: boolean;
  webcamArSupported: boolean;
  status: XRCapabilityStatus;
  reason?: string;
}

/**
 * Checks whether standard browser webcam capture (getUserMedia) is available
 * for marker-based AR fallback on laptops/desktops without WebXR.
 */
export function detectWebcamARAvailability(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    typeof navigator.mediaDevices !== 'undefined' &&
    typeof navigator.mediaDevices.getUserMedia === 'function'
  );
}

/**
 * Queries real WebXR hardware/browser capabilities via navigator.xr.isSessionSupported.
 * Never fabricates XR support on unsupported desktop browsers.
 */
export async function detectXRCapabilities(): Promise<XRCapabilityReport> {
  const webcamArSupported = detectWebcamARAvailability();

  if (typeof navigator === 'undefined' || !('xr' in navigator) || !navigator.xr) {
    return {
      navigatorXrAvailable: false,
      arSupported: false,
      vrSupported: false,
      webcamArSupported,
      status: 'xr_unavailable',
      reason: 'WebXR API (navigator.xr) is not available in this browser.',
    };
  }

  const xr = navigator.xr;
  let arSupported = false;
  let vrSupported = false;

  try {
    arSupported = await xr.isSessionSupported('immersive-ar');
  } catch {
    arSupported = false;
  }

  try {
    vrSupported = await xr.isSessionSupported('immersive-vr');
  } catch {
    vrSupported = false;
  }

  let status: XRCapabilityStatus = 'xr_unavailable';
  if (arSupported && vrSupported) {
    status = 'ar_vr_supported';
  } else if (arSupported) {
    status = 'ar_supported';
  } else if (vrSupported) {
    status = 'vr_supported';
  }

  return {
    navigatorXrAvailable: true,
    arSupported,
    vrSupported,
    webcamArSupported,
    status,
    reason:
      status === 'xr_unavailable'
        ? 'No immersive-ar or immersive-vr hardware/runtime detected.'
        : undefined,
  };
}

export interface QPSurfaceParams {
  Q: number[][];
  c: number[];
  optX1?: number;
  optX2?: number;
  optObj?: number;
  isDemoPreset: boolean;
  label: string;
}

/**
 * Evaluates f(x1, x2) = 0.5 * x^T Q x + c^T x in mathematical coordinates,
 * matching ConvexQPSurface3D.tsx.
 */
export function evaluateQuadraticObjective(
  Q: number[][],
  c: number[],
  x1: number,
  x2: number
): number {
  const q11 = Q[0]?.[0] ?? 2;
  const q12 = Q[0]?.[1] ?? 0;
  const q22 = Q[1]?.[1] ?? 2;
  const c1 = c[0] ?? 0;
  const c2 = c[1] ?? 0;
  return 0.5 * (q11 * x1 * x1 + 2 * q12 * x1 * x2 + q22 * x2 * x2) + c1 * x1 + c2 * x2;
}
