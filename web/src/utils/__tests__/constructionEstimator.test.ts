import { describe, it, expect } from 'vitest';
import {
  DEMO_ROOM_PRESET,
  DEMO_TILE_PRESET,
  DEMO_SUPPLIERS_PRESET,
  computeRoomMetrics,
  estimateFlooringTiles,
  estimatePaint,
  estimateConcrete,
  buildMaterialMilpPayload,
} from '../constructionEstimator';

describe('VØRTEX Construction Material Estimator & MILP Formulation', () => {
  it('matches the 5m x 4m x 3m demonstration scenario with 600x600mm tiles & 10% wastage', () => {
    const room = computeRoomMetrics(DEMO_ROOM_PRESET);
    expect(room.floorAreaM2).toBeCloseTo(20, 6);
    expect(room.wallAreaM2).toBeCloseTo(54, 6);
    expect(room.volumeM3).toBeCloseTo(60, 6);

    const tiles = estimateFlooringTiles(room.floorAreaM2, DEMO_TILE_PRESET);
    expect(tiles.tileAreaM2).toBeCloseTo(0.36, 6);
    expect(tiles.requiredCoverageM2).toBeCloseTo(22.0, 6);
    expect(tiles.estimatedTiles).toBe(Math.ceil(22.0 / 0.36)); // 62 tiles
  });

  it('computes paint and concrete estimates with consistent units', () => {
    const paint = estimatePaint(54, {
      openingDeductionM2: 4,
      coverageM2PerLitre: 10,
      coats: 2,
      containerSizeLitres: 5,
      pricePerContainer: 35,
    });
    expect(paint.netWallAreaM2).toBe(50);
    expect(paint.requiredLitres).toBe(10);
    expect(paint.containersRequired).toBe(2);
    expect(paint.estimatedCost).toBe(70);

    const concrete = estimateConcrete(5, 4, { slabThicknessMm: 150, pricePerM3: 120 });
    expect(concrete.volumeM3).toBeCloseTo(3.0, 6);
    expect(concrete.estimatedCost).toBeCloseTo(360, 6);
  });

  it('builds a valid MILP purchasing optimization payload', () => {
    const payload = buildMaterialMilpPayload(DEMO_SUPPLIERS_PRESET, 22.0, 300.0);
    expect(payload.solver_type).toBe('MILP');
    expect(payload.sense).toBe('MINIMIZE');
    expect(payload.backend).toBe('CPU');
    expect(payload.A.length).toBe(2); // coverage + budget
    expect(payload.b[0]).toBe(-22.0);
    expect(payload.b[1]).toBe(300.0);
    expect(payload.variable_types).toEqual(['INTEGER', 'INTEGER', 'INTEGER']);
  });
});
