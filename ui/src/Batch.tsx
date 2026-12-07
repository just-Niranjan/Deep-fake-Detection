import { useState } from "react";
import { metric, predict, type PredictRow } from "./api";

const CHUNK = 20;

export function BatchPane() {
  const [rows, setRows] = useState<(PredictRow & { url: string })[]>([]);
  const [model, setModel] = useState("f1");
  const [filter, setFilter] = useState("all");
  const [sort, setSort] = useState<"score" | "name" | "time">("score");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState({ done: 0, total: 0 });

  async function onFiles(list: FileList | null) {
    if (!list?.length) return;
    const files = [...list];
    setRows((current) => {
      current.forEach((row) => URL.revokeObjectURL(row.url));
      return [];
    });
    setBusy(true);
    setError("");
    setProgress({ done: 0, total: files.length });
    const collected: (PredictRow & { url: string })[] = [];
    try {
      for (let start = 0; start < files.length; start += CHUNK) {
        const slice = files.slice(start, start + CHUNK);
        const form = new FormData();
        form.set("model", model);
        slice.forEach((file) => form.append("files", file));
        const body = await predict(form);
        collected.push(...body.results.map((row, index) => ({ ...row, url: URL.createObjectURL(slice[index]) })));
        setRows([...collected]);
        setProgress({ done: collected.length, total: files.length });
      }
    } catch (err) {
      setRows([...collected]);
      setError(err instanceof Error ? err.message : "Scoring failed");
    } finally {
      setBusy(false);
    }
  }

  const shown = rows
    .filter((row) => filter === "all" || row.zone === filter)
    .sort((a, b) => {
      if (sort === "name") return a.name.localeCompare(b.name);
      if (sort === "time") return a.timings_ms.total - b.timings_ms.total;
      return b.score - a.score;
    });
  const counts = rows.reduce<Record<string, number>>((acc, row) => {
    acc[row.zone_label] = (acc[row.zone_label] || 0) + 1;
    return acc;
  }, {});

  function download(kind: "csv" | "json") {
    const slim = shown.map((row) => ({
      name: row.name,
      verdict: row.zone_label,
      score: row.score,
      milliseconds: row.timings_ms.total,
    }));
    const text = kind === "json"
      ? JSON.stringify(slim, null, 2)
      : ["name,verdict,score,milliseconds", ...slim.map((row) => `${csv(row.name)},${csv(row.verdict)},${row.score},${row.milliseconds}`)].join("\n");
    const blob = new Blob([text], { type: kind === "json" ? "application/json" : "text/csv" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = kind === "json" ? "batch.json" : "batch.csv";
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <section>
      <div className="card raised">
        <h2>Batch</h2>
        <div className="row-actions">
          <button type="button" className="btn" aria-pressed={model === "f1"} onClick={() => setModel("f1")}>F1</button>
          <button type="button" className="btn" aria-pressed={model === "f2"} onClick={() => setModel("f2")}>F2</button>
          <label className="btn">
            Choose images
            <input className="file" type="file" accept="image/jpeg,image/png,image/webp" multiple onChange={(event) => void onFiles(event.target.files)} />
          </label>
        </div>
        {busy ? <p>Scoring {progress.done} of {progress.total}</p> : null}
        {error ? <p className="error" role="alert">{error}</p> : null}
        {rows.length ? <p>{Object.entries(counts).map(([name, count]) => `${name}: ${count}`).join(" · ")}</p> : null}
      </div>
      {rows.length ? (
        <div className="card raised" style={{ marginTop: 16 }}>
          <div className="filters">
            <label>Filter
              <select value={filter} onChange={(event) => setFilter(event.target.value)} aria-label="Filter verdicts">
                <option value="all">All</option>
                <option value="likely_fake">Likely fake</option>
                <option value="uncertain_leans_fake">Uncertain, leans fake</option>
                <option value="likely_real">Likely real</option>
              </select>
            </label>
            <button type="button" className="btn" onClick={() => setSort("score")}>Sort by score</button>
            <button type="button" className="btn" onClick={() => setSort("name")}>Sort by name</button>
            <button type="button" className="btn" onClick={() => setSort("time")}>Sort by time</button>
            <button type="button" className="btn" onClick={() => download("csv")}>Export CSV</button>
            <button type="button" className="btn" onClick={() => download("json")}>Export JSON</button>
          </div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Image</th><th>Name</th><th>Verdict</th><th>Score</th><th>Time</th></tr></thead>
              <tbody>
                {shown.map((row) => (
                  <tr key={row.url}>
                    <td><img className="thumb" src={row.url} alt="" /></td>
                    <td>{row.name}</td>
                    <td className={`zone ${row.zone}`}>{row.zone_label}</td>
                    <td>{metric(row.score)}</td>
                    <td>{metric(row.timings_ms.total)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="limit">{rows[0].limitation}</p>
        </div>
      ) : null}
    </section>
  );
}

function csv(value: string): string {
  return `"${value.replaceAll("\"", "\"\"")}"`;
}
