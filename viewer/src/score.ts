import type { CellResult } from "./api";

/** Colour for a defect probability: green when clear, amber when uncertain, red when likely defective. */
export function colour(p: number): string {
  const t = Math.min(Math.max(p, 0), 1);
  const stops: [number, [number, number, number]][] = [
    [0, [52, 211, 153]],
    [0.5, [251, 191, 36]],
    [1, [239, 68, 68]],
  ];
  const i = t <= 0.5 ? 0 : 1;
  const [t0, c0] = stops[i] as [number, [number, number, number]];
  const [t1, c1] = stops[i + 1] as [number, [number, number, number]];
  const f = (t - t0) / (t1 - t0);
  const mix = c0.map((v, k) => Math.round(v + f * ((c1[k] as number) - v)));
  return `rgb(${mix.join(", ")})`;
}

export interface Agreement {
  defective: number;
  flagged: number;
  caught: number;
  falseAlarms: number;
  missed: number;
}

/** How the flags compare with the experts' grades, where a cell graded 2/3 or more is defective. */
export function agreement(cells: CellResult[], labels: number[] | null, threshold: number): Agreement | null {
  if (!labels || labels.length !== cells.length) return null;
  let defective = 0;
  let flagged = 0;
  let caught = 0;
  cells.forEach((cell, i) => {
    const truth = (labels[i] ?? 0) >= 0.5;
    const flag = cell.probability >= threshold;
    if (truth) defective++;
    if (flag) flagged++;
    if (truth && flag) caught++;
  });
  return { defective, flagged, caught, falseAlarms: flagged - caught, missed: defective - caught };
}

export function worst(cells: CellResult[], count: number): CellResult[] {
  return [...cells].sort((a, b) => b.probability - a.probability).slice(0, count);
}

/** Cells per grade band, for the strip under the summary. */
export function bands(cells: CellResult[], edges: number[] = [0.25, 0.5, 0.75]): number[] {
  const out = new Array<number>(edges.length + 1).fill(0);
  for (const cell of cells) {
    const k = edges.findIndex((e) => cell.probability < e);
    const index = k === -1 ? edges.length : k;
    out[index] = (out[index] ?? 0) + 1;
  }
  return out;
}

export function gradeLabel(grade: number | null | undefined): string {
  if (grade === null || grade === undefined) return "not graded";
  const names: Record<string, string> = { "0": "0, functional", "0.3333": "1/3", "0.6667": "2/3", "1": "1, defective" };
  return names[String(Math.round(grade * 10000) / 10000)] ?? grade.toFixed(2);
}
