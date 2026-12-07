import type { PredictRow } from "./api";
import { metric } from "./api";

export function Gauge({ score, balanced, strict, zone }: { score: number; balanced: number; strict: number; zone: string }) {
  const point = (frac: number, radius: number) => {
    const a = Math.PI + Math.PI * frac;
    return [110 + radius * Math.cos(a), 112 + radius * Math.sin(a)];
  };
  const arc = (from: number, to: number, color: string) => {
    const [x1, y1] = point(from, 64);
    const [x2, y2] = point(to, 64);
    return <path d={`M ${x1} ${y1} A 64 64 0 0 1 ${x2} ${y2}`} stroke={color} strokeWidth="12" fill="none" />;
  };
  const [kx, ky] = point(score, 64);
  const [bx, by] = point(balanced, 74);
  const [sx, sy] = point(strict, 74);
  return (
    <svg className="gauge" viewBox="0 0 220 140" role="img" aria-label={`Score ${metric(score)}, zone ${zone}`}>
      <path d="M 46 112 A 64 64 0 0 1 174 112" stroke="currentColor" strokeOpacity="0.25" strokeWidth="12" fill="none" />
      {arc(0, balanced, "var(--real)")}
      {arc(balanced, strict, "var(--uncertain)")}
      {arc(strict, 1, "var(--fake)")}
      <circle cx={bx} cy={by} r="3" fill="currentColor" />
      <circle cx={sx} cy={sy} r="3" fill="currentColor" />
      <circle cx={kx} cy={ky} r="8" fill="var(--base)" stroke="var(--accent)" strokeWidth="3" />
      <text x="110" y="108" textAnchor="middle" fill="currentColor" fontSize="12">{metric(score)}</text>
    </svg>
  );
}

export function Verdict({ row, preview }: { row: PredictRow; preview?: string }) {
  const box = row.preprocess.crop_box;
  const rates = row.test_at_thresholds;
  return (
    <article className="card raised" aria-live="polite">
      <div className="gauge-wrap">
        <Gauge score={row.score} balanced={row.thresholds.balanced} strict={row.thresholds.strict} zone={row.zone_label} />
        <p className="muted">{row.name}</p>
        <p className={`zone ${row.zone}`}>{row.zone_label}</p>
        <p className="score">{metric(row.score)}</p>
        <p>{row.meaning}</p>
      </div>
      <p className="muted">
        Strict threshold {metric(row.thresholds.strict)}. On the saved test set this caught {metric(rates.strict.recall)} of fakes
        and marked {metric(rates.strict.fpr)} of reals. {rates.strict.note}
      </p>
      <p className="muted">
        Balanced threshold {metric(row.thresholds.balanced)}. On the saved test set this caught {metric(rates.balanced.recall)} of fakes
        and marked {metric(rates.balanced.fpr)} of reals. {rates.balanced.note}
      </p>
      {row.known_label ? <p>Known label for this sample: {row.known_label}.</p> : null}
      <div className="card well" style={{ marginTop: 12 }}>
        <h2>Input check</h2>
        <p>{row.preprocess.original_width} × {row.preprocess.original_height} px</p>
        <ul>{row.preprocess.steps.map((step) => <li key={step}>{step}</li>)}</ul>
        {preview ? (
          <div className="preview-wrap">
            <img src={preview} alt="Submitted image with the 224 crop outlined" />
            <div
              className="crop-box"
              style={{ left: `${box.left * 100}%`, top: `${box.top * 100}%`, width: `${box.width * 100}%`, height: `${box.height * 100}%` }}
            />
          </div>
        ) : null}
        {row.preprocess.warnings.length ? (
          <ul className="warnings">{row.preprocess.warnings.map((line) => <li key={line}>{line}</li>)}</ul>
        ) : <p className="muted">No input warnings.</p>}
      </div>
      <p className="limit">{row.limitation}</p>
      <p className="muted">Scored in {metric(row.timings_ms.total)} ms.</p>
    </article>
  );
}

export function SeriesChart({ series }: { series: { label: string; points: { condition: string; roc_auc: number | string }[] }[] }) {
  return (
    <div className="plot">
      {series.map((family) => (
        <div key={family.label} style={{ marginBottom: 10 }}>
          <strong>{family.label}</strong>
          {family.points.map((point) => {
            const value = typeof point.roc_auc === "number" ? point.roc_auc : null;
            return (
              <div className="bar-row" key={point.condition}>
                <span>{point.condition}</span>
                <div className="bar-track">
                  {value !== null ? <div className="bar-fill" style={{ width: `${value * 100}%` }} /> : null}
                </div>
                <span>{metric(point.roc_auc)}</span>
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}
