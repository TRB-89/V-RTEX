export interface Point2D {
  x: number;
  y: number;
}

export interface HomographyResult {
  valid: boolean;
  /** Maps metric plane (X_mm, Y_mm, 1) -> image (u, v, 1) */
  planeToImage: number[];
  /** Maps image (u, v, 1) -> metric plane (X_mm, Y_mm, 1) */
  imageToPlane: number[];
  reprojectionErrorPx: number;
  reason?: string;
}

export interface DistanceUnits {
  mm: number;
  cm: number;
  m: number;
  ft: number;
}

/**
 * Solves an 8x8 linear system A * x = b via Gaussian elimination with partial pivoting.
 */
function solveLinearSystem8(A: number[][], b: number[]): number[] | null {
  const n = 8;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(M[r][col]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-10) return null;

    if (pivotRow !== col) {
      [M[col], M[pivotRow]] = [M[pivotRow], M[col]];
    }

    const pivot = M[col][col];
    for (let j = col; j <= n; j++) {
      M[col][j] /= pivot;
    }

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= n; j++) {
        M[r][j] -= factor * M[col][j];
      }
    }
  }

  return M.map((row) => row[n]);
}

function invert3x3(m: number[]): number[] | null {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
  const invDet = 1 / det;
  return [
    A * invDet, D * invDet, G * invDet,
    B * invDet, E * invDet, H * invDet,
    C * invDet, F * invDet, I * invDet,
  ];
}

export function applyHomography(H: number[], p: Point2D): Point2D | null {
  const w = H[6] * p.x + H[7] * p.y + H[8];
  if (!Number.isFinite(w) || Math.abs(w) < 1e-9) return null;
  const x = (H[0] * p.x + H[1] * p.y + H[2]) / w;
  const y = (H[3] * p.x + H[4] * p.y + H[5]) / w;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return { x, y };
}

function polygonSignedArea(pts: Point2D[]): number {
  let area = 0;
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length;
    area += pts[i].x * pts[j].y - pts[j].x * pts[i].y;
  }
  return area * 0.5;
}

/**
 * Computes a calibrated 2D planar homography between the 4 physical corners of a square
 * reference marker (side = markerSizeMm) and its 4 detected image corners in pixels.
 */
export function computePlanarHomography(
  imageCorners: Point2D[],
  markerSizeMm: number
): HomographyResult {
  if (!Array.isArray(imageCorners) || imageCorners.length !== 4) {
    return {
      valid: false,
      planeToImage: [],
      imageToPlane: [],
      reprojectionErrorPx: Infinity,
      reason: 'Exactly 4 marker corners are required.',
    };
  }
  if (!Number.isFinite(markerSizeMm) || markerSizeMm <= 0) {
    return {
      valid: false,
      planeToImage: [],
      imageToPlane: [],
      reprojectionErrorPx: Infinity,
      reason: 'Marker physical size must be > 0 mm.',
    };
  }

  const areaPx = Math.abs(polygonSignedArea(imageCorners));
  if (areaPx < 100) {
    return {
      valid: false,
      planeToImage: [],
      imageToPlane: [],
      reprojectionErrorPx: Infinity,
      reason: 'Detected marker area is too small or degenerate (< 100 px²).',
    };
  }

  // Canonical square marker corners in mm: (0,0), (S,0), (S,S), (0,S)
  const planeCorners: Point2D[] = [
    { x: 0, y: 0 },
    { x: markerSizeMm, y: 0 },
    { x: markerSizeMm, y: markerSizeMm },
    { x: 0, y: markerSizeMm },
  ];

  const A: number[][] = [];
  const b: number[] = [];

  for (let k = 0; k < 4; k++) {
    const X = planeCorners[k].x;
    const Y = planeCorners[k].y;
    const u = imageCorners[k].x;
    const v = imageCorners[k].y;

    A.push([X, Y, 1, 0, 0, 0, -u * X, -u * Y]);
    b.push(u);

    A.push([0, 0, 0, X, Y, 1, -v * X, -v * Y]);
    b.push(v);
  }

  const h8 = solveLinearSystem8(A, b);
  if (!h8) {
    return {
      valid: false,
      planeToImage: [],
      imageToPlane: [],
      reprojectionErrorPx: Infinity,
      reason: 'Singular homography matrix (collinear marker corners).',
    };
  }

  const planeToImage = [...h8, 1];
  const imageToPlane = invert3x3(planeToImage);
  if (!imageToPlane) {
    return {
      valid: false,
      planeToImage: [],
      imageToPlane: [],
      reprojectionErrorPx: Infinity,
      reason: 'Homography matrix is non-invertible.',
    };
  }

  // Compute max reprojection error in pixels
  let maxErr = 0;
  for (let k = 0; k < 4; k++) {
    const proj = applyHomography(planeToImage, planeCorners[k]);
    if (!proj) {
      return {
        valid: false,
        planeToImage: [],
        imageToPlane: [],
        reprojectionErrorPx: Infinity,
        reason: 'Homography projection failed.',
      };
    }
    const err = Math.hypot(proj.x - imageCorners[k].x, proj.y - imageCorners[k].y);
    if (err > maxErr) maxErr = err;
  }

  if (maxErr > 3.0) {
    return {
      valid: false,
      planeToImage: [],
      imageToPlane: [],
      reprojectionErrorPx: maxErr,
      reason: `Unstable calibration (reprojection error ${maxErr.toFixed(2)} px > 3.0 px).`,
    };
  }

  return {
    valid: true,
    planeToImage,
    imageToPlane,
    reprojectionErrorPx: maxErr,
  };
}

export function convertMmToUnits(mm: number): DistanceUnits {
  const safeMm = Math.max(0, mm);
  return {
    mm: safeMm,
    cm: safeMm / 10,
    m: safeMm / 1000,
    ft: safeMm / 304.8,
  };
}

export function computePlanarDistanceMm(p1: Point2D, p2: Point2D): number {
  return Math.hypot(p2.x - p1.x, p2.y - p1.y);
}

/**
 * Computes perimeter (m) and area (m^2, ft^2) for a planar polygon whose vertices are in millimetres.
 */
export function computePlanarPolygonMetrics(verticesMm: Point2D[]): {
  perimeterM: number;
  areaM2: number;
  areaFt2: number;
} {
  if (verticesMm.length < 3) {
    return { perimeterM: 0, areaM2: 0, areaFt2: 0 };
  }

  let perimeterMm = 0;
  for (let i = 0; i < verticesMm.length; i++) {
    const j = (i + 1) % verticesMm.length;
    perimeterMm += computePlanarDistanceMm(verticesMm[i], verticesMm[j]);
  }

  const areaMm2 = Math.abs(polygonSignedArea(verticesMm));
  const areaM2 = areaMm2 / 1_000_000;
  const areaFt2 = areaM2 * 10.7639104167;

  return {
    perimeterM: perimeterMm / 1000,
    areaM2,
    areaFt2,
  };
}
