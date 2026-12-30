export type CellType = "auto" | "mono" | "poly";

export interface Health {
  status: string;
  version: string;
  samples: number;
}

export interface Sample {
  module: number;
  type: "mono" | "poly";
  cells: number;
  rows: number;
  cols: number;
  defective: number;
}

export interface CellResult {
  index: number;
  row: number;
  col: number;
  box: [number, number, number, number];
  probability: number;
  defect_chance: number;
  grades: [number, number, number, number];
  grade: string;
  flagged: boolean;
  heatmap?: number[][];
}

export interface ModuleResult {
  rows: number;
  cols: number;
  type: "mono" | "poly";
  type_given: boolean;
  mono_share?: number;
  width: number;
  height: number;
  summary: {
    cells: number;
    flagged: number;
    flagged_share: number;
    mean_probability: number;
    worst: { row: number; col: number; probability: number }[];
  };
  cells: CellResult[];
}

export interface Options {
  type: CellType;
  rows?: number;
  cols?: number;
}

const base = "/api";

async function failure(response: Response): Promise<Error> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return new Error(body.detail);
  } catch {
    // the body was not JSON
  }
  return new Error(`${response.status} ${response.statusText}`);
}

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${base}${path}`);
  if (!response.ok) throw await failure(response);
  return (await response.json()) as T;
}

export const health = () => getJson<Health>("/health");
export const samples = () => getJson<Sample[]>("/samples");
export const sampleLabels = (module: number) => getJson<number[]>(`/samples/${module}/labels`);

export async function sampleImage(module: number): Promise<File> {
  const response = await fetch(`${base}/samples/${module}.png`);
  if (!response.ok) throw await failure(response);
  return new File([await response.blob()], `module_${module}.png`, { type: "image/png" });
}

function query(options: Options, extra: Record<string, string>): string {
  const params: Record<string, string> = { type: options.type, ...extra };
  if (options.rows && options.cols) {
    params.rows = String(options.rows);
    params.cols = String(options.cols);
  }
  return new URLSearchParams(params).toString();
}

export async function predict(file: File, options: Options, signal?: AbortSignal): Promise<ModuleResult> {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(`${base}/predict/module?${query(options, { heatmaps: "true" })}`, {
    method: "POST",
    body: form,
    signal,
  });
  if (!response.ok) throw await failure(response);
  return (await response.json()) as ModuleResult;
}

export async function downloadCsv(file: File, options: Options): Promise<void> {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(`${base}/predict/module?${query(options, { output: "csv" })}`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) throw await failure(response);
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = `${file.name.replace(/\.[^.]+$/, "")}_cells.csv`;
  link.click();
  URL.revokeObjectURL(url);
}
