import { describe, it, expect } from 'vitest';
import {
  analyzeImagePolygon,
  analyzePolygonMm,
  clientPointToVideoImageCoords,
  computePlanarHomography,
  computeRectangularHomography,
  applyHomography,
  computePlanarDistanceMm,
  computePlanarPolygonMetrics,
  convertMmToUnits,
  normalizedLandmarkToImageCoords,
  validateRectangleCornersMm,
} from '../spatialGeometry';

describe('VØRTEX Spatial Planar Geometry', () => {
  it('computes accurate planar homography and metric distance from 4 marker corners', () => {
    // 100mm x 100mm marker occupying 200px x 200px in image space (2 px/mm)
    const imageCorners = [
      { x: 100, y: 100 },
      { x: 300, y: 100 },
      { x: 300, y: 300 },
      { x: 100, y: 300 },
    ];
    const h = computePlanarHomography(imageCorners, 100);
    expect(h.valid).toBe(true);
    expect(h.reprojectionErrorPx).toBeLessThan(0.01);

    // Points 400px apart horizontally -> 200mm
    const p1 = applyHomography(h.imageToPlane, { x: 100, y: 100 });
    const p2 = applyHomography(h.imageToPlane, { x: 500, y: 100 });
    expect(p1).not.toBeNull();
    expect(p2).not.toBeNull();
    const distMm = computePlanarDistanceMm(p1!, p2!);
    expect(distMm).toBeCloseTo(200, 4);

    const units = convertMmToUnits(distMm);
    expect(units.cm).toBeCloseTo(20, 4);
    expect(units.m).toBeCloseTo(0.2, 4);
    expect(units.ft).toBeCloseTo(200 / 304.8, 4);
  });

  it('rejects degenerate or collinear marker corners', () => {
    const collinear = [
      { x: 0, y: 0 },
      { x: 100, y: 0 },
      { x: 200, y: 0 },
      { x: 300, y: 0 },
    ];
    const h = computePlanarHomography(collinear, 100);
    expect(h.valid).toBe(false);
  });

  it('computes accurate polygon perimeter and area in m^2', () => {
    // 5m x 4m rectangle in mm
    const rectMm = [
      { x: 0, y: 0 },
      { x: 5000, y: 0 },
      { x: 5000, y: 4000 },
      { x: 0, y: 4000 },
    ];
    const metrics = computePlanarPolygonMetrics(rectMm);
    expect(metrics.areaM2).toBeCloseTo(20, 6);
    expect(metrics.perimeterM).toBeCloseTo(18, 6);
  });

  it('calibrates A4 rectangular reference and converts mirrored landmarks', () => {
    const a4Px = [
      { x: 100, y: 100 },
      { x: 310, y: 100 },
      { x: 310, y: 397 },
      { x: 100, y: 397 },
    ];
    const hom = computeRectangularHomography(a4Px, 210, 297);
    expect(hom.valid).toBe(true);

    const pUnmirrored = normalizedLandmarkToImageCoords({ x: 0.25, y: 0.5 }, 640, 480, false);
    expect(pUnmirrored).toEqual({ x: 160, y: 240 });

    const pMirrored = normalizedLandmarkToImageCoords({ x: 0.25, y: 0.5 }, 640, 480, true);
    expect(pMirrored).toEqual({ x: 480, y: 240 });
  });

  it('validates planar rectangle geometry and rejects skewed quads', () => {
    const good = validateRectangleCornersMm([
      { x: 0, y: 0 },
      { x: 3000, y: 0 },
      { x: 3000, y: 2000 },
      { x: 0, y: 2000 },
    ]);
    expect(good.valid).toBe(true);
    expect(good.lengthM).toBeCloseTo(3.0, 4);
    expect(good.widthM).toBeCloseTo(2.0, 4);
    expect(good.areaM2).toBeCloseTo(6.0, 4);

    const bad = validateRectangleCornersMm([
      { x: 0, y: 0 },
      { x: 3000, y: 0 },
      { x: 1000, y: 2000 },
      { x: 0, y: 2000 },
    ]);
    expect(bad.valid).toBe(false);
  });

  it('analyzes known 2000x1000mm quadrilateral, reversed ordering, irregular quad, and rejects self-intersection', () => {
    // Known test geometry: A=(0,0), B=(2000,0), C=(2000,1000), D=(0,1000)
    const known = analyzePolygonMm([
      { x: 0, y: 0 },
      { x: 2000, y: 0 },
      { x: 2000, y: 1000 },
      { x: 0, y: 1000 },
    ]);
    expect(known.valid).toBe(true);
    expect(known.areaM2).toBeCloseTo(2.0, 6);
    expect(known.perimeterM).toBeCloseTo(6.0, 6);
    expect(known.edgeLengthsMm).toEqual([2000, 1000, 2000, 1000]);
    expect(known.centroidMm.x).toBeCloseTo(1000, 4);
    expect(known.centroidMm.y).toBeCloseTo(500, 4);

    // Reversed vertex ordering
    const reversed = analyzePolygonMm([
      { x: 0, y: 1000 },
      { x: 2000, y: 1000 },
      { x: 2000, y: 0 },
      { x: 0, y: 0 },
    ]);
    expect(reversed.valid).toBe(true);
    expect(reversed.areaM2).toBeCloseTo(2.0, 6);
    expect(reversed.perimeterM).toBeCloseTo(6.0, 6);

    // Irregular quadrilateral (trapezoid): not reported as rectangle
    const irregular = analyzePolygonMm([
      { x: 0, y: 0 },
      { x: 3000, y: 0 },
      { x: 2000, y: 1000 },
      { x: 0, y: 1000 },
    ]);
    expect(irregular.valid).toBe(true);
    expect(irregular.areaM2).toBeCloseTo(2.5, 6);
    expect(irregular.rectangleFit).toBeNull();

    // Self-intersecting bowtie rejected
    const bowtie = analyzePolygonMm([
      { x: 0, y: 0 },
      { x: 2000, y: 1000 },
      { x: 2000, y: 0 },
      { x: 0, y: 1000 },
    ]);
    expect(bowtie.valid).toBe(false);

    // Duplicate vertices rejected
    const dup = analyzePolygonMm([
      { x: 0, y: 0 },
      { x: 1, y: 1 },
      { x: 2000, y: 0 },
      { x: 0, y: 1000 },
    ]);
    expect(dup.valid).toBe(false);
  });

  it('validates uncalibrated image polygons and maps object-contain fullscreen clicks accurately', () => {
    const validImg = analyzeImagePolygon([
      { x: 100, y: 100 },
      { x: 300, y: 100 },
      { x: 300, y: 250 },
      { x: 100, y: 250 },
    ]);
    expect(validImg.valid).toBe(true);
    expect(validImg.centroidPx.x).toBeCloseTo(200, 4);
    expect(validImg.centroidPx.y).toBeCloseTo(175, 4);

    const bowtieImg = analyzeImagePolygon([
      { x: 100, y: 100 },
      { x: 300, y: 250 },
      { x: 300, y: 100 },
      { x: 100, y: 250 },
    ]);
    expect(bowtieImg.valid).toBe(false);

    // 1920x1080 fullscreen viewport containing 640x480 (4:3) video -> 1440x1080 centered content (240px left/right bars)
    const rect = { left: 0, top: 0, width: 1920, height: 1080 };
    // Click inside left letterbox bar -> null
    expect(clientPointToVideoImageCoords(100, 540, rect, 640, 480)).toBeNull();
    // Click exact center -> (320, 240)
    const center = clientPointToVideoImageCoords(960, 540, rect, 640, 480);
    expect(center).not.toBeNull();
    expect(center!.x).toBeCloseTo(320, 4);
    expect(center!.y).toBeCloseTo(240, 4);
    // Click top-left of active video content (240, 0) -> (0, 0)
    const topLeft = clientPointToVideoImageCoords(240, 0, rect, 640, 480);
    expect(topLeft!.x).toBeCloseTo(0, 4);
    expect(topLeft!.y).toBeCloseTo(0, 4);
  });
});
