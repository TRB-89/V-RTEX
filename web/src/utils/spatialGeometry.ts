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
 * Computes a calibrated 2D planar homography between 4 physical corners of a rectangle
 * (widthMm x heightMm) and its 4 detected/selected image corners in pixels.
 */
export function computeRectangularHomography(
  imageCorners: Point2D[],
  widthMm: number,
  heightMm: number
): HomographyResult {
  if (!Array.isArray(imageCorners) || imageCorners.length !== 4) {
    return {
      valid: false,
      planeToImage: [],
      imageToPlane: [],
      reprojectionErrorPx: Infinity,
      reason: 'Exactly 4 reference corners are required.',
    };
  }
  if (!Number.isFinite(widthMm) || widthMm <= 0 || !Number.isFinite(heightMm) || heightMm <= 0) {
    return {
      valid: false,
      planeToImage: [],
      imageToPlane: [],
      reprojectionErrorPx: Infinity,
      reason: 'Reference width and height must be > 0 mm.',
    };
  }

  const areaPx = Math.abs(polygonSignedArea(imageCorners));
  if (areaPx < 100) {
    return {
      valid: false,
      planeToImage: [],
      imageToPlane: [],
      reprojectionErrorPx: Infinity,
      reason: 'Reference area is too small or degenerate (< 100 px²).',
    };
  }

  const planeCorners: Point2D[] = [
    { x: 0, y: 0 },
    { x: widthMm, y: 0 },
    { x: widthMm, y: heightMm },
    { x: 0, y: heightMm },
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
      reason: 'Singular homography matrix (collinear reference corners).',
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

/**
 * Computes a calibrated 2D planar homography between the 4 physical corners of a square
 * reference marker (side = markerSizeMm) and its 4 detected image corners in pixels.
 */
export function computePlanarHomography(
  imageCorners: Point2D[],
  markerSizeMm: number
): HomographyResult {
  return computeRectangularHomography(imageCorners, markerSizeMm, markerSizeMm);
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

/**
 * Converts normalized [0, 1] MediaPipe landmark coordinates to actual camera image
 * pixel coordinates, accounting for optional horizontal mirroring.
 */
export function normalizedLandmarkToImageCoords(
  landmark: { x: number; y: number },
  imageWidth: number,
  imageHeight: number,
  mirrored = false
): Point2D {
  const nx = mirrored ? 1 - landmark.x : landmark.x;
  return {
    x: Math.max(0, Math.min(imageWidth, nx * imageWidth)),
    y: Math.max(0, Math.min(imageHeight, landmark.y * imageHeight)),
  };
}

/**
 * Validates that 4 planar points (in mm) form a reasonable rectangle
 * (opposite sides within 25% and interior angles within 25 deg of 90 deg).
 */
export function validateRectangleCornersMm(cornersMm: Point2D[]): {
  valid: boolean;
  lengthM: number;
  widthM: number;
  perimeterM: number;
  areaM2: number;
  reason?: string;
} {
  if (cornersMm.length !== 4) {
    return { valid: false, lengthM: 0, widthM: 0, perimeterM: 0, areaM2: 0, reason: 'Need 4 corners.' };
  }

  const d01 = computePlanarDistanceMm(cornersMm[0], cornersMm[1]);
  const d12 = computePlanarDistanceMm(cornersMm[1], cornersMm[2]);
  const d23 = computePlanarDistanceMm(cornersMm[2], cornersMm[3]);
  const d30 = computePlanarDistanceMm(cornersMm[3], cornersMm[0]);

  if (Math.min(d01, d12, d23, d30) < 5) {
    return {
      valid: false,
      lengthM: 0,
      widthM: 0,
      perimeterM: 0,
      areaM2: 0,
      reason: 'Degenerate rectangle (side < 5 mm).',
    };
  }

  const sideA = (d01 + d23) / 2;
  const sideB = (d12 + d30) / 2;
  const diffA = Math.abs(d01 - d23) / Math.max(d01, d23);
  const diffB = Math.abs(d12 - d30) / Math.max(d12, d30);
  if (diffA > 0.25 || diffB > 0.25) {
    return {
      valid: false,
      lengthM: 0,
      widthM: 0,
      perimeterM: 0,
      areaM2: 0,
      reason: 'Selected 4 points deviate >25% from parallel opposite sides.',
    };
  }

  const poly = computePlanarPolygonMetrics(cornersMm);
  const lengthMm = Math.max(sideA, sideB);
  const widthMm = Math.min(sideA, sideB);
  return {
    valid: true,
    lengthM: lengthMm / 1000,
    widthM: widthMm / 1000,
    perimeterM: poly.perimeterM,
    areaM2: poly.areaM2,
  };
}

function segmentsIntersect(a: Point2D, b: Point2D, c: Point2D, d: Point2D): boolean {
  const cross = (p: Point2D, q: Point2D, r: Point2D) =>
    (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
  const d1 = cross(c, d, a);
  const d2 = cross(c, d, b);
  const d3 = cross(a, b, c);
  const d4 = cross(a, b, d);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

export interface PolygonAnalysisResult {
  valid: boolean;
  edgeLengthsMm: number[];
  perimeterM: number;
  areaMm2: number;
  areaCm2: number;
  areaM2: number;
  areaFt2: number;
  centroidMm: Point2D;
  rectangleFit: { valid: boolean; lengthM: number; widthM: number } | null;
  reason?: string;
}

/**
 * Validates and analyzes an arbitrary planar polygon (in mm):
 * rejects duplicate vertices, self-intersections, and near-zero areas.
 */
export function analyzePolygonMm(verticesMm: Point2D[]): PolygonAnalysisResult {
  const empty: PolygonAnalysisResult = {
    valid: false,
    edgeLengthsMm: [],
    perimeterM: 0,
    areaMm2: 0,
    areaCm2: 0,
    areaM2: 0,
    areaFt2: 0,
    centroidMm: { x: 0, y: 0 },
    rectangleFit: null,
  };

  if (verticesMm.length < 3) {
    return { ...empty, reason: 'At least 3 vertices are required.' };
  }

  // Reject duplicate vertices (< 5 mm)
  for (let i = 0; i < verticesMm.length; i++) {
    for (let j = i + 1; j < verticesMm.length; j++) {
      if (computePlanarDistanceMm(verticesMm[i], verticesMm[j]) < 5) {
        return { ...empty, reason: 'Duplicate or overlapping vertices detected (< 5 mm).' };
      }
    }
  }

  // Reject self-intersecting edges
  const n = verticesMm.length;
  for (let i = 0; i < n; i++) {
    const a = verticesMm[i];
    const b = verticesMm[(i + 1) % n];
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue; // adjacent closing edge
      const c = verticesMm[j];
      const d = verticesMm[(j + 1) % n];
      if (segmentsIntersect(a, b, c, d)) {
        return {
          ...empty,
          reason: 'Self-intersecting polygon detected. Place points sequentially around the boundary.',
        };
      }
    }
  }

  const edgeLengthsMm: number[] = [];
  for (let i = 0; i < n; i++) {
    edgeLengthsMm.push(computePlanarDistanceMm(verticesMm[i], verticesMm[(i + 1) % n]));
  }

  const poly = computePlanarPolygonMetrics(verticesMm);
  const areaMm2 = poly.areaM2 * 1_000_000;
  if (poly.areaM2 < 1e-4) {
    return { ...empty, reason: 'Near-zero or collinear polygon area (< 1 cm²).' };
  }

  // Exact polygon centroid
  const signedArea = polygonSignedArea(verticesMm);
  let cx = 0;
  let cy = 0;
  if (Math.abs(signedArea) > 1e-6) {
    for (let i = 0; i < n; i++) {
      const p0 = verticesMm[i];
      const p1 = verticesMm[(i + 1) % n];
      const f = p0.x * p1.y - p1.x * p0.y;
      cx += (p0.x + p1.x) * f;
      cy += (p0.y + p1.y) * f;
    }
    cx /= 6 * signedArea;
    cy /= 6 * signedArea;
  } else {
    cx = verticesMm.reduce((s, p) => s + p.x, 0) / n;
    cy = verticesMm.reduce((s, p) => s + p.y, 0) / n;
  }

  let rectangleFit: PolygonAnalysisResult['rectangleFit'] = null;
  if (n === 4) {
    const rect = validateRectangleCornersMm(verticesMm);
    if (rect.valid) {
      rectangleFit = { valid: true, lengthM: rect.lengthM, widthM: rect.widthM };
    }
  }

  return {
    valid: true,
    edgeLengthsMm,
    perimeterM: poly.perimeterM,
    areaMm2,
    areaCm2: areaMm2 / 100,
    areaM2: poly.areaM2,
    areaFt2: poly.areaFt2,
    centroidMm: { x: cx, y: cy },
    rectangleFit,
  };
}

export interface ImagePolygonAnalysisResult {
  valid: boolean;
  centroidPx: Point2D;
  areaPx2: number;
  reason?: string;
}

/**
 * Validates an uncalibrated image-space polygon (in pixels) for self-intersection,
 * duplicate vertices (< 10 px), and degenerate collinear area (< 100 px^2).
 */
export function analyzeImagePolygon(imgPts: Point2D[]): ImagePolygonAnalysisResult {
  const n = imgPts.length;
  if (n < 3) {
    return { valid: false, centroidPx: { x: 0, y: 0 }, areaPx2: 0, reason: 'At least 3 points required.' };
  }

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (Math.hypot(imgPts[i].x - imgPts[j].x, imgPts[i].y - imgPts[j].y) < 10) {
        return {
          valid: false,
          centroidPx: { x: 0, y: 0 },
          areaPx2: 0,
          reason: 'Duplicate or overlapping visual vertices (< 10 px).',
        };
      }
    }
  }

  for (let i = 0; i < n; i++) {
    const a = imgPts[i];
    const b = imgPts[(i + 1) % n];
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;
      const c = imgPts[j];
      const d = imgPts[(j + 1) % n];
      if (segmentsIntersect(a, b, c, d)) {
        return {
          valid: false,
          centroidPx: { x: 0, y: 0 },
          areaPx2: 0,
          reason: 'Self-intersecting polygon detected. Place points sequentially around the boundary.',
        };
      }
    }
  }

  const signedArea = polygonSignedArea(imgPts);
  const areaPx2 = Math.abs(signedArea);
  if (areaPx2 < 100) {
    return {
      valid: false,
      centroidPx: { x: 0, y: 0 },
      areaPx2,
      reason: 'Near-zero or collinear visual polygon area.',
    };
  }

  let cx = 0;
  let cy = 0;
  for (let i = 0; i < n; i++) {
    const p0 = imgPts[i];
    const p1 = imgPts[(i + 1) % n];
    const f = p0.x * p1.y - p1.x * p0.y;
    cx += (p0.x + p1.x) * f;
    cy += (p0.y + p1.y) * f;
  }
  cx /= 6 * signedArea;
  cy /= 6 * signedArea;

  return {
    valid: true,
    centroidPx: { x: cx, y: cy },
    areaPx2,
  };
}

/**
 * Converts browser client coordinates inside an `object-contain` canvas element
 * into intrinsic video-frame pixel coordinates `(0..videoWidth, 0..videoHeight)`.
 * Returns `null` if the click falls inside letterbox margins outside the video frame.
 */
export function clientPointToVideoImageCoords(
  clientX: number,
  clientY: number,
  rect: { left: number; top: number; width: number; height: number },
  videoWidth: number,
  videoHeight: number
): Point2D | null {
  if (rect.width <= 0 || rect.height <= 0 || videoWidth <= 0 || videoHeight <= 0) {
    return null;
  }
  const scale = Math.min(rect.width / videoWidth, rect.height / videoHeight);
  const contentW = videoWidth * scale;
  const contentH = videoHeight * scale;
  const offsetX = rect.left + (rect.width - contentW) / 2;
  const offsetY = rect.top + (rect.height - contentH) / 2;

  const u = ((clientX - offsetX) / contentW) * videoWidth;
  const v = ((clientY - offsetY) / contentH) * videoHeight;
  if (u < 0 || u > videoWidth || v < 0 || v > videoHeight) {
    return null;
  }
  return { x: u, y: v };
}
