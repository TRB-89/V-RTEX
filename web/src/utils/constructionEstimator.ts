export interface RoomDimensions {
  lengthM: number;
  widthM: number;
  heightM: number;
  lengthSource: 'CAMERA' | 'MANUAL';
  widthSource: 'CAMERA' | 'MANUAL';
  heightSource: 'MANUAL';
}

export interface TileSpec {
  tileWidthMm: number;
  tileLengthMm: number;
  wastagePercent: number;
  pricePerTile: number;
}

export interface PaintSpec {
  openingDeductionM2: number;
  coverageM2PerLitre: number;
  coats: number;
  containerSizeLitres: number;
  pricePerContainer: number;
}

export interface ConcreteSpec {
  slabThicknessMm: number;
  pricePerM3: number;
}

export interface MaterialSupplier {
  id: string;
  name: string;
  packageCoverage: number; // m^2 (tiles), L (paint), or m^3 (concrete)
  pricePerPackage: number;
  maxStockPackages: number;
}

export const DEMO_ROOM_PRESET: RoomDimensions = {
  lengthM: 5.0,
  widthM: 4.0,
  heightM: 3.0,
  lengthSource: 'MANUAL',
  widthSource: 'MANUAL',
  heightSource: 'MANUAL',
};

export const DEMO_TILE_PRESET: TileSpec = {
  tileWidthMm: 600,
  tileLengthMm: 600,
  wastagePercent: 10,
  pricePerTile: 4.5,
};

export const DEMO_SUPPLIERS_PRESET: MaterialSupplier[] = [
  {
    id: 'sup_alpha',
    name: 'Supplier A (4 m²/box)',
    packageCoverage: 4.0,
    pricePerPackage: 48.0,
    maxStockPackages: 10,
  },
  {
    id: 'sup_beta',
    name: 'Supplier B (2.5 m²/box)',
    packageCoverage: 2.5,
    pricePerPackage: 31.0,
    maxStockPackages: 15,
  },
  {
    id: 'sup_gamma',
    name: 'Supplier C (6 m²/pallet)',
    packageCoverage: 6.0,
    pricePerPackage: 68.0,
    maxStockPackages: 8,
  },
];

export function computeRoomMetrics(room: RoomDimensions) {
  const L = Math.max(0, room.lengthM);
  const W = Math.max(0, room.widthM);
  const H = Math.max(0, room.heightM);
  const floorAreaM2 = L * W;
  const wallAreaM2 = 2 * (L + W) * H;
  const volumeM3 = floorAreaM2 * H;
  return { floorAreaM2, wallAreaM2, volumeM3 };
}

export function estimateFlooringTiles(floorAreaM2: number, spec: TileSpec) {
  const tileAreaM2 = Math.max(1e-6, (spec.tileWidthMm / 1000) * (spec.tileLengthMm / 1000));
  const wastageFactor = 1 + Math.max(0, spec.wastagePercent) / 100;
  const requiredCoverageM2 = Math.max(0, floorAreaM2) * wastageFactor;
  const estimatedTiles = Math.ceil(requiredCoverageM2 / tileAreaM2);
  const estimatedCost = estimatedTiles * Math.max(0, spec.pricePerTile);

  return {
    tileAreaM2,
    requiredCoverageM2,
    estimatedTiles,
    estimatedCost,
  };
}

export function estimatePaint(wallAreaM2: number, spec: PaintSpec) {
  const netWallAreaM2 = Math.max(0, wallAreaM2 - Math.max(0, spec.openingDeductionM2));
  const coverage = Math.max(0.1, spec.coverageM2PerLitre);
  const coats = Math.max(1, Math.round(spec.coats));
  const requiredLitres = (netWallAreaM2 * coats) / coverage;
  const containerSize = Math.max(0.1, spec.containerSizeLitres);
  const containersRequired = Math.ceil(requiredLitres / containerSize);
  const estimatedCost = containersRequired * Math.max(0, spec.pricePerContainer);

  return {
    netWallAreaM2,
    requiredLitres,
    containersRequired,
    estimatedCost,
  };
}

export function estimateConcrete(lengthM: number, widthM: number, spec: ConcreteSpec) {
  const thicknessM = Math.max(0, spec.slabThicknessMm) / 1000;
  const volumeM3 = Math.max(0, lengthM) * Math.max(0, widthM) * thicknessM;
  const estimatedCost = volumeM3 * Math.max(0, spec.pricePerM3);
  return { volumeM3, estimatedCost };
}

/**
 * Formulates a genuine MILP purchasing optimization payload for VORTEX /api/v1/solve:
 *   min sum(price_i * x_i)
 *   s.t. sum(coverage_i * x_i) >= requiredCoverage
 *        sum(price_i * x_i) <= budget (if budget > 0)
 *        0 <= x_i <= maxStock_i, x_i integer
 */
export function buildMaterialMilpPayload(
  suppliers: MaterialSupplier[],
  requiredCoverage: number,
  maxBudget?: number | null
): Record<string, any> {
  const c = suppliers.map((s) => s.pricePerPackage);
  // Coverage constraint: -sum(coverage_i * x_i) <= -requiredCoverage
  const A: number[][] = [suppliers.map((s) => -s.packageCoverage)];
  const b: number[] = [-Math.max(0, requiredCoverage)];
  const constraint_types: string[] = ['LEQ'];

  if (maxBudget !== undefined && maxBudget !== null && maxBudget > 0) {
    A.push(suppliers.map((s) => s.pricePerPackage));
    b.push(maxBudget);
    constraint_types.push('LEQ');
  }

  return {
    solver_type: 'MILP',
    sense: 'MINIMIZE',
    backend: 'CPU',
    c,
    A,
    b,
    constraint_types,
    variable_types: suppliers.map(() => 'INTEGER'),
    bounds: suppliers.map((s) => ({
      lower: 0.0,
      upper: Math.max(0, Math.floor(s.maxStockPackages)),
    })),
    options: {
      node_limit: 5000,
      time_limit_sec: 15.0,
    },
  };
}
