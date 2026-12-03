import React from 'react';
import type { RoomDimensions, TileSpec } from '../utils/constructionEstimator';

interface FloorPlan2DProps {
  room: RoomDimensions;
  tileSpec?: TileSpec;
  showTileGrid?: boolean;
}

export const FloorPlan2D: React.FC<FloorPlan2DProps> = ({
  room,
  tileSpec,
  showTileGrid = true,
}) => {
  const L = Math.max(0.5, room.lengthM);
  const W = Math.max(0.5, room.widthM);

  const svgW = 440;
  const svgH = 260;
  const pad = 48;
  const maxDrawW = svgW - pad * 2;
  const maxDrawH = svgH - pad * 2;
  const scale = Math.min(maxDrawW / L, maxDrawH / W);

  const rectW = L * scale;
  const rectH = W * scale;
  const rx = (svgW - rectW) / 2;
  const ry = (svgH - rectH) / 2;

  const tileWm = (tileSpec?.tileWidthMm ?? 600) / 1000;
  const tileLm = (tileSpec?.tileLengthMm ?? 600) / 1000;
  const cols = showTileGrid && tileLm > 0.05 ? Math.min(40, Math.floor(L / tileLm)) : 0;
  const rows = showTileGrid && tileWm > 0.05 ? Math.min(40, Math.floor(W / tileWm)) : 0;

  return (
    <div className="bg-obsidian border border-graphite-border rounded-sm p-3 font-mono text-xs">
      <div className="flex items-center justify-between text-[11px] text-violet-muted mb-2">
        <span className="uppercase tracking-wider text-chrome font-semibold">
          2D Dimensioned Floor Plan
        </span>
        <span>
          Area: {(L * W).toFixed(2)} m² · Vol: {(L * W * room.heightM).toFixed(2)} m³
        </span>
      </div>

      <svg
        viewBox={`0 0 ${svgW} ${svgH}`}
        className="w-full h-56 bg-[#08080C] border border-graphite-border/60 rounded-sm"
      >
        {/* Room Footprint */}
        <rect
          x={rx}
          y={ry}
          width={rectW}
          height={rectH}
          fill="#12131C"
          stroke="#E7E8EF"
          strokeWidth={1.5}
        />

        {/* Tile Layout Grid Preview */}
        {Array.from({ length: cols }).map((_, idx) => {
          const xPos = rx + (idx + 1) * tileLm * scale;
          if (xPos >= rx + rectW - 1) return null;
          return (
            <line
              key={`vc-${idx}`}
              x1={xPos}
              y1={ry}
              x2={xPos}
              y2={ry + rectH}
              stroke="#2514ED"
              strokeOpacity={0.35}
              strokeWidth={0.75}
            />
          );
        })}
        {Array.from({ length: rows }).map((_, idx) => {
          const yPos = ry + (idx + 1) * tileWm * scale;
          if (yPos >= ry + rectH - 1) return null;
          return (
            <line
              key={`hr-${idx}`}
              x1={rx}
              y1={yPos}
              x2={rx + rectW}
              y2={yPos}
              stroke="#2514ED"
              strokeOpacity={0.35}
              strokeWidth={0.75}
            />
          );
        })}

        {/* Length Dimension Line (Top) */}
        <line x1={rx} y1={ry - 16} x2={rx + rectW} y2={ry - 16} stroke="#9CA3AF" strokeWidth={1} />
        <line x1={rx} y1={ry - 21} x2={rx} y2={ry - 11} stroke="#9CA3AF" strokeWidth={1} />
        <line
          x1={rx + rectW}
          y1={ry - 21}
          x2={rx + rectW}
          y2={ry - 11}
          stroke="#9CA3AF"
          strokeWidth={1}
        />
        <text
          x={rx + rectW / 2}
          y={ry - 22}
          fill="#E7E8EF"
          fontSize="11"
          textAnchor="middle"
        >
          L = {L.toFixed(2)} m ({room.lengthSource})
        </text>

        {/* Width Dimension Line (Left) */}
        <line x1={rx - 16} y1={ry} x2={rx - 16} y2={ry + rectH} stroke="#9CA3AF" strokeWidth={1} />
        <line x1={rx - 21} y1={ry} x2={rx - 11} y2={ry} stroke="#9CA3AF" strokeWidth={1} />
        <line
          x1={rx - 21}
          y1={ry + rectH}
          x2={rx - 11}
          y2={ry + rectH}
          stroke="#9CA3AF"
          strokeWidth={1}
        />
        <text
          x={rx - 22}
          y={ry + rectH / 2}
          fill="#E7E8EF"
          fontSize="11"
          textAnchor="middle"
          transform={`rotate(-90, ${rx - 22}, ${ry + rectH / 2})`}
        >
          W = {W.toFixed(2)} m ({room.widthSource})
        </text>
      </svg>
    </div>
  );
};
