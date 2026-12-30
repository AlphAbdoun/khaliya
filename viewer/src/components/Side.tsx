import type { CellResult, ModuleResult } from "../api";
import { agreement, bands, colour, gradeLabel, worst } from "../score";
import { CellZoom } from "./CellZoom";

const GRADES = ["0", "1/3", "2/3", "1"];

export function Summary({ name, result, labels, threshold }: { name: string; result: ModuleResult; labels: number[] | null; threshold: number }) {
  const flagged = result.cells.filter((c) => c.probability >= threshold).length;
  const strip = bands(result.cells);
  const match = agreement(result.cells, labels, threshold);
  const typeNote = result.type_given
    ? "as given"
    : `detected, ${Math.round((result.type === "mono" ? result.mono_share ?? 1 : 1 - (result.mono_share ?? 0)) * 100)}% of cells agree`;
  return (
    <section className="panel">
      <h2>{name}</h2>
      <div className="kpis">
        <div>
          <span className="big">{flagged}</span>
          <span className="muted">of {result.cells.length} cells flagged</span>
        </div>
        <div>
          <span className="big">{Math.round(result.summary.mean_probability * 100)}%</span>
          <span className="muted">mean defect probability</span>
        </div>
      </div>
      <div className="strip" title="Cells by defect probability">
        {strip.map((n, i) => (
          <span key={i} style={{ flex: n, background: colour((i + 0.5) / strip.length) }}>
            {n > 2 ? n : ""}
          </span>
        ))}
      </div>
      <div className="strip-legend muted">
        <span>under 25%</span>
        <span>over 75%</span>
      </div>
      <dl className="facts">
        <dt>Layout</dt>
        <dd>
          {result.rows} by {result.cols}
        </dd>
        <dt>Cell type</dt>
        <dd>
          {result.type === "mono" ? "Monocrystalline" : "Polycrystalline"}, {typeNote}
        </dd>
      </dl>
      {match && (
        <div className="experts">
          <h3>Against the experts' grades</h3>
          <div className="kpis three">
            <div>
              <span className="big good">{match.caught}</span>
              <span className="muted">of {match.defective} defective caught</span>
            </div>
            <div>
              <span className="big">{match.missed}</span>
              <span className="muted">missed</span>
            </div>
            <div>
              <span className="big">{match.falseAlarms}</span>
              <span className="muted">false alarms</span>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

export function CellPanel({
  cell,
  image,
  label,
  showHeat,
}: {
  cell: CellResult;
  image: HTMLImageElement | null;
  label: number | null | undefined;
  showHeat: boolean;
}) {
  return (
    <section className="panel">
      <h2>
        Cell at row {cell.row + 1}, column {cell.col + 1}
      </h2>
      <div className="cell-body">
        <CellZoom image={image} cell={cell} showHeat={showHeat} />
        <div className="cell-facts">
          <div>
            <span className="big" style={{ color: colour(cell.probability) }}>
              {Math.round(cell.probability * 100)}%
            </span>
            <span className="muted">defect probability</span>
          </div>
          <div className="grades">
            {cell.grades.map((p, i) => (
              <div key={i} className="grade">
                <span className="muted">{GRADES[i]}</span>
                <span className="bar">
                  <span style={{ width: `${p * 100}%`, background: colour(i / 3) }} />
                </span>
                <span className="mono">{Math.round(p * 100)}%</span>
              </div>
            ))}
          </div>
          {label !== undefined && (
            <p className="muted">
              Experts graded it <strong>{gradeLabel(label)}</strong>
            </p>
          )}
        </div>
      </div>
    </section>
  );
}

export function Worst({ cells, onSelect, selected }: { cells: CellResult[]; onSelect: (i: number) => void; selected: number | null }) {
  return (
    <section className="panel">
      <h2>Most likely defective</h2>
      <ol className="worst">
        {worst(cells, 8).map((c) => (
          <li key={c.index} className={c.index === selected ? "active" : ""} onClick={() => onSelect(c.index)}>
            <span className="dot" style={{ background: colour(c.probability) }} />
            <span>
              Row {c.row + 1}, column {c.col + 1}
            </span>
            <span className="mono">{Math.round(c.probability * 100)}%</span>
          </li>
        ))}
      </ol>
    </section>
  );
}
