import { describe, it, expect } from 'vitest';
import {
  computePlanarHomography,
  applyHomography,
  computePlanarDistanceMm,
  computePlanarPolygonMetrics,
  convertMmToUnits,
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
});
