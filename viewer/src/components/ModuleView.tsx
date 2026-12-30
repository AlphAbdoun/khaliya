import { useEffect, useRef } from "react";
import type { CellResult, ModuleResult } from "../api";
import { colour } from "../score";

interface Props {
  imageUrl: string;
  result: ModuleResult;
  labels: number[] | null;
  threshold: number;
  selected: number | null;
  onSelect: (index: number) => void;
  showTint: boolean;
  showHeat: boolean;
  showExperts: boolean;
}

const HEAT_SCALE = 0.25;

/** Draws every cell's heat grid into one canvas laid over the module image. */
function drawHeat(canvas: HTMLCanvasElement, result: ModuleResult) {
  canvas.width = Math.round(result.width * HEAT_SCALE);
  canvas.height = Math.round(result.height * HEAT_SCALE);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (const cell of result.cells) {
    const grid = cell.heatmap;
    if (!grid) continue;
    const [x0, y0, x1, y1] = cell.box.map((v) => v * HEAT_SCALE) as [number, number, number, number];
    const n = grid.length;
    const w = (x1 - x0) / n;
    const h = (y1 - y0) / n;
    grid.forEach((row, r) =>
      row.forEach((v, c) => {
        if (v < 0.02) return;
        ctx.fillStyle = `rgba(239, 68, 68, ${Math.min(0.85, v * 0.85).toFixed(3)})`;
        ctx.fillRect(x0 + c * w, y0 + r * h, w + 0.5, h + 0.5);
      }),
    );
  }
}

export function ModuleView({ imageUrl, result, labels, threshold, selected, onSelect, showTint, showHeat, showExperts }: Props) {
  const heat = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (heat.current) drawHeat(heat.current, result);
  }, [result]);

  const stroke = Math.max(3, result.width / 400);
  const marker = Math.max(8, result.width / 160);

  const box = (cell: CellResult) => {
    const [x0, y0, x1, y1] = cell.box;
    const flagged = cell.probability >= threshold;
    const isSelected = cell.index === selected;
    const expert = labels?.[cell.index];
    return (
      <g key={cell.index} onClick={() => onSelect(cell.index)} className="cell">
        <rect
          x={x0}
          y={y0}
          width={x1 - x0}
          height={y1 - y0}
          fill={showTint ? colour(cell.probability) : "transparent"}
          fillOpacity={showTint ? (flagged ? 0.16 : 0.06) : 0}
          stroke={showTint || flagged ? colour(cell.probability) : "transparent"}
          strokeWidth={flagged ? stroke * 1.6 : stroke * 0.6}
          strokeOpacity={flagged ? 1 : 0.6}
        />
        {showExperts && expert !== undefined && expert !== null && expert >= 0.5 && (
          <circle cx={x1 - marker * 1.6} cy={y0 + marker * 1.6} r={marker} className="expert" strokeWidth={stroke * 0.7} />
        )}
        {isSelected && (
          <rect
            x={x0 - stroke}
            y={y0 - stroke}
            width={x1 - x0 + 2 * stroke}
            height={y1 - y0 + 2 * stroke}
            className="selected"
            strokeWidth={stroke * 1.4}
          />
        )}
      </g>
    );
  };

  return (
    <div className="module-view" style={{ aspectRatio: `${result.width} / ${result.height}` }}>
      <img src={imageUrl} alt="Electroluminescence image of the module" />
      <canvas ref={heat} className="heat" style={{ opacity: showHeat ? 1 : 0 }} />
      <svg viewBox={`0 0 ${result.width} ${result.height}`} preserveAspectRatio="none">
        {result.cells.map(box)}
      </svg>
    </div>
  );
}
