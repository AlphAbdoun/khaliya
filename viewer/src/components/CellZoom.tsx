import { useEffect, useRef } from "react";
import type { CellResult } from "../api";

interface Props {
  image: HTMLImageElement | null;
  cell: CellResult;
  showHeat: boolean;
}

const SIZE = 300;

export function CellZoom({ image, cell, showHeat }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const node = canvas.current;
    const ctx = node?.getContext("2d");
    if (!node || !ctx || !image) return;
    node.width = SIZE;
    node.height = SIZE;
    const [x0, y0, x1, y1] = cell.box;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(image, x0, y0, x1 - x0, y1 - y0, 0, 0, SIZE, SIZE);
    const grid = cell.heatmap;
    if (!showHeat || !grid) return;
    const step = SIZE / grid.length;
    grid.forEach((row, r) =>
      row.forEach((v, c) => {
        if (v < 0.02) return;
        ctx.fillStyle = `rgba(239, 68, 68, ${Math.min(0.75, v * 0.75).toFixed(3)})`;
        ctx.fillRect(c * step, r * step, step + 0.5, step + 0.5);
      }),
    );
  }, [image, cell, showHeat]);
  return <canvas ref={canvas} className="zoom" aria-label={`Cell at row ${cell.row + 1}, column ${cell.col + 1}`} />;
}
