import { useCallback, useEffect, useState } from "react";
import * as api from "./api";
import type { CellType, Health, ModuleResult, Sample } from "./api";
import { ModuleView } from "./components/ModuleView";
import { CellPanel, Summary, Worst } from "./components/Side";

interface Loaded {
  file: File;
  name: string;
  url: string;
  sample: number | null;
}

export function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [type, setType] = useState<CellType>("auto");
  const [layout, setLayout] = useState<{ rows: number; cols: number } | null>(null);
  const [result, setResult] = useState<ModuleResult | null>(null);
  const [labels, setLabels] = useState<number[] | null>(null);
  const [threshold, setThreshold] = useState(0.5);
  const [selected, setSelected] = useState<number | null>(null);
  const [showTint, setShowTint] = useState(true);
  const [showHeat, setShowHeat] = useState(true);
  const [showExperts, setShowExperts] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dropping, setDropping] = useState(false);

  useEffect(() => {
    api.health().then(setHealth, () => setHealth(null));
    api.samples().then(setSamples, () => setSamples([]));
  }, []);

  const open = useCallback((file: File, sample: number | null) => {
    setLoaded((previous) => {
      if (previous) URL.revokeObjectURL(previous.url);
      const name = sample === null ? file.name : `Test module ${sample}`;
      return { file, name, url: URL.createObjectURL(file), sample };
    });
    setResult(null);
    setSelected(null);
    setLabels(null);
    setLayout(null);
    if (sample !== null) api.sampleLabels(sample).then(setLabels, () => setLabels(null));
  }, []);

  const openSample = useCallback(
    (module: number) => {
      setError(null);
      api.sampleImage(module).then((file) => open(file, module), (e: Error) => setError(e.message));
    },
    [open],
  );

  useEffect(() => {
    if (!loaded) return;
    const picture = new Image();
    picture.onload = () => setImage(picture);
    picture.src = loaded.url;
  }, [loaded]);

  useEffect(() => {
    if (!loaded) return;
    const controller = new AbortController();
    setBusy(true);
    setError(null);
    api
      .predict(loaded.file, { type, ...(layout ?? {}) }, controller.signal)
      .then((r) => {
        setResult(r);
        setSelected((s) => s ?? r.cells.reduce((best, c) => (c.probability > (r.cells[best]?.probability ?? -1) ? c.index : best), 0));
      })
      .catch((e: Error) => {
        if (e.name !== "AbortError") setError(e.message);
      })
      .finally(() => setBusy(false));
    return () => controller.abort();
  }, [loaded, type, layout]);

  const choose = (files: FileList | null) => {
    const file = files?.[0];
    if (file) open(file, null);
  };
  const cell = result && selected !== null ? result.cells[selected] : undefined;

  return (
    <div
      className={`app${dropping ? " dropping" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDropping(true);
      }}
      onDragLeave={() => setDropping(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDropping(false);
        choose(e.dataTransfer.files);
      }}
    >
      <header>
        <div className="brand">
          <div className="logo" aria-hidden>
            {Array.from({ length: 6 }, (_, i) => (
              <span key={i} />
            ))}
          </div>
          <div>
            <h1>Khaliya</h1>
            <p className="muted">Defects in solar cells from electroluminescence images</p>
          </div>
        </div>
        <div className="controls">
          <span className={`status ${health ? "up" : "down"}`}>{health ? `Service ${health.version}` : "Service offline"}</span>
          {samples.length > 0 && (
            <select value={loaded?.sample ?? ""} onChange={(e) => e.target.value && openSample(Number(e.target.value))} aria-label="Test module">
              <option value="">Test modules</option>
              {samples.map((s) => (
                <option key={s.module} value={s.module}>
                  Module {s.module}, {s.type}, {s.defective} defective
                </option>
              ))}
            </select>
          )}
          <label className="button primary">
            Open module image
            <input type="file" accept="image/*,.tif,.tiff" hidden onChange={(e) => choose(e.target.files)} />
          </label>
          {loaded && result && (
            <button onClick={() => api.downloadCsv(loaded.file, { type, ...(layout ?? {}) }).catch((e: Error) => setError(e.message))}>
              CSV
            </button>
          )}
        </div>
      </header>

      {error && <div className="error">{error}</div>}

      {!loaded ? (
        <div className="empty">
          <label className="drop">
            <input type="file" accept="image/*,.tif,.tiff" hidden onChange={(e) => choose(e.target.files)} />
            <strong>Drop an EL image of a module here, or click to choose one</strong>
            <span className="muted">
              Cropped to the module and seen front-on. The cells are found along the dark gaps, the cell type is detected, and
              every cell gets a defect probability and a heat map.
            </span>
          </label>
          {samples.length > 0 && (
            <>
              <h3>Or open one of the nine test modules the models never saw</h3>
              <div className="samples">
                {samples.map((s) => (
                  <button key={s.module} className="sample" onClick={() => openSample(s.module)}>
                    <strong>Module {s.module}</strong>
                    <span className="muted">
                      {s.type}, {s.rows} by {s.cols}
                    </span>
                    <span className="muted">{s.defective} defective cells</span>
                  </button>
                ))}
              </div>
            </>
          )}
        </div>
      ) : (
        <main>
          <section className="panel module-panel">
            <div className="toolbar">
              <label className="check">
                <input type="checkbox" checked={showTint} onChange={(e) => setShowTint(e.target.checked)} /> Defect probability
              </label>
              <label className="check">
                <input type="checkbox" checked={showHeat} onChange={(e) => setShowHeat(e.target.checked)} /> Heat maps
              </label>
              {labels && (
                <label className="check">
                  <input type="checkbox" checked={showExperts} onChange={(e) => setShowExperts(e.target.checked)} /> Experts' defects
                </label>
              )}
              <label className="slider">
                Flag at <span className="mono">{Math.round(threshold * 100)}%</span>
                <input type="range" min={0.1} max={0.9} step={0.05} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
              </label>
              <select value={type} onChange={(e) => setType(e.target.value as CellType)} aria-label="Cell type">
                <option value="auto">Type: detect</option>
                <option value="mono">Mono</option>
                <option value="poly">Poly</option>
              </select>
              <select
                value={layout ? `${layout.rows}x${layout.cols}` : ""}
                onChange={(e) => {
                  const [rows, cols] = e.target.value.split("x").map(Number);
                  setLayout(rows && cols ? { rows, cols } : null);
                }}
                aria-label="Layout"
              >
                <option value="">Layout: detect</option>
                {["6x10", "6x12", "6x9", "6x8", "5x10", "10x6", "12x6"].map((l) => (
                  <option key={l} value={l}>
                    {l.replace("x", " by ")}
                  </option>
                ))}
              </select>
              {busy && <span className="muted">Scoring…</span>}
            </div>
            {result ? (
              <ModuleView
                imageUrl={loaded.url}
                result={result}
                labels={labels}
                threshold={threshold}
                selected={selected}
                onSelect={setSelected}
                showTint={showTint}
                showHeat={showHeat}
                showExperts={showExperts && Boolean(labels)}
              />
            ) : (
              <div className="placeholder">
                <img src={loaded.url} alt="" />
              </div>
            )}
            {labels && showExperts && (
              <p className="muted legend">
                White rings mark cells the experts graded 2/3 or 1. Thick borders mark flagged cells.
              </p>
            )}
          </section>
          {result && (
            <aside>
              <Summary name={loaded.name} result={result} labels={labels} threshold={threshold} />
              {cell && <CellPanel cell={cell} image={image} label={labels ? (labels[cell.index] ?? null) : undefined} showHeat={showHeat} />}
              <Worst cells={result.cells} onSelect={setSelected} selected={selected} />
            </aside>
          )}
        </main>
      )}
    </div>
  );
}
