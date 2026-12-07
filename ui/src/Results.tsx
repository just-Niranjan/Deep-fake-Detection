import { useEffect, useState } from "react";
import { apiUrl, getJson, metric } from "./api";
import { SeriesChart } from "./widgets";

interface Figure { name: string; caption: string; png: boolean; csv: boolean }
interface ResultsPayload {
  kpis: Record<string, Record<string, unknown>>;
  series: Record<string, { label: string; points: { condition: string; roc_auc: number | string }[] }[]>;
  acceptance: { id: string; criterion: string; result: string; evidence: string }[];
  figures: Figure[];
  facts: Record<string, Record<string, unknown>>;
  findings: string[];
}

export default function Results() {
  const [data, setData] = useState<ResultsPayload | null>(null);
  const [error, setError] = useState("");
  const [open, setOpen] = useState<Figure | null>(null);
  const [family, setFamily] = useState("f1");

  useEffect(() => {
    getJson<ResultsPayload>("/api/results").then(setData).catch((err: Error) => setError(err.message));
  }, []);

  if (error) return <p className="error" role="alert">{error}</p>;
  if (!data) return <p>Loading results from the project files…</p>;

  return (
    <div className="content-auto">
      <div className="kpis">
        {(["f1", "f2"] as const).map((key) => {
          const kpi = data.kpis[key];
          return (
            <article className="card raised" key={key}>
              <h2>{String(kpi.label || key)}</h2>
              <p><b>{metric(kpi.accuracy)}</b> clean accuracy</p>
              <p>AUC {metric(kpi.roc_auc)}</p>
              <p>Fakes caught {metric(kpi.recall)}</p>
              <p>False-alarm rate {metric(kpi.fpr)}</p>
              <p className="muted">Strict operating point, n={metric(kpi.n)}. Source {key === "f1" ? "runs/eval/f1_cls/metrics.json" : "runs/eval/f2_mac/metrics.json"}.</p>
            </article>
          );
        })}
      </div>
      <section className="card raised" style={{ marginTop: 16 }}>
        <h2>Robustness</h2>
        <div className="row-actions" role="group" aria-label="Model for the chart">
          <button type="button" className="btn" aria-pressed={family === "f1"} onClick={() => setFamily("f1")}>F1</button>
          <button type="button" className="btn" aria-pressed={family === "f2"} onClick={() => setFamily("f2")}>F2</button>
        </div>
        <SeriesChart series={data.series[family] || []} />
      </section>
      <section className="card raised" style={{ marginTop: 16 }}>
        <h2>Findings</h2>
        <ul>{data.findings.map((line) => <li key={line}>{line}</li>)}</ul>
      </section>
      <section className="card raised" style={{ marginTop: 16 }}>
        <h2>Acceptance</h2>
        <div className="table-wrap">
          <table>
            <thead><tr><th>ID</th><th>Result</th><th>What was required</th><th>From the files</th></tr></thead>
            <tbody>
              {data.acceptance.map((row) => (
                <tr key={row.id}>
                  <td>{row.id}</td>
                  <td><span className={`chip ${row.result}`}>{row.result}</span></td>
                  <td>{row.criterion}</td>
                  <td>{row.evidence}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <section className="card raised" style={{ marginTop: 16 }}>
        <h2>Model facts</h2>
        <div className="kpis">
          {(["f1", "f2"] as const).map((key) => {
            const fact = data.facts[key] || {};
            return (
              <div key={key}>
                <h3>{key.toUpperCase()}</h3>
                <p>Backbone {metric(fact.backbone)}</p>
                <p>Head {metric(fact.head_type)}</p>
                <p>LoRA from block {metric(fact.lora_start_block)}, rank {metric(fact.lora_rank)}, alpha {metric(fact.lora_alpha)}</p>
                <p>Samples seen {metric(fact.samples_seen)}</p>
                <p>Precision {metric(fact.precision)}</p>
                <p>Manifest {metric(fact.manifest_hash_short)}</p>
              </div>
            );
          })}
        </div>
      </section>
      <section className="card raised" style={{ marginTop: 16 }}>
        <h2>Figures</h2>
        <div className="gallery">
          {data.figures.map((figure) => (
            <button type="button" className="raised" key={figure.name} onClick={() => setOpen(figure)}>
              {figure.png ? (
                <img src={apiUrl(`/api/figures/${figure.name}.webp`)} alt="" loading="lazy" decoding="async" />
              ) : <p>not available</p>}
              <strong>{figure.name}</strong>
              <span className="muted">{figure.caption}</span>
            </button>
          ))}
        </div>
      </section>
      {open ? (
        <div className="lightbox" role="dialog" aria-modal="true" aria-label={open.name}>
          <div className="card raised">
            {open.png ? <img src={apiUrl(`/api/figures/${open.name}.png`)} alt={open.caption} /> : <p>not available</p>}
            <p>{open.caption}</p>
            <button type="button" className="btn" onClick={() => setOpen(null)}>Close</button>
          </div>
        </div>
      ) : null}
    </div>
  );
}
