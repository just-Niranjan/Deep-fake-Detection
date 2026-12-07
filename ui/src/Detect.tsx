import { useEffect, useRef, useState } from "react";
import { apiUrl, getJson, predict, type PredictRow } from "./api";
import { Verdict } from "./widgets";

interface Sample { id: string; url: string }

export default function Detect({ model, setModel }: { model: string; setModel: (value: string) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [preview, setPreview] = useState<string>();
  const [row, setRow] = useState<PredictRow | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    getJson<{ samples: Sample[] }>("/api/samples").then((body) => setSamples(body.samples)).catch(() => setSamples([]));
  }, []);

  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const file = event.clipboardData?.files?.[0];
      if (file) void runFile(file);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  });

  async function runFile(file: File) {
    if (preview) URL.revokeObjectURL(preview);
    const url = URL.createObjectURL(file);
    setPreview(url);
    const form = new FormData();
    form.set("model", model);
    form.set("stress", "false");
    form.set("saliency", "false");
    form.append("files", file);
    await send(form);
  }

  async function runSample(sample: Sample) {
    setPreview(apiUrl(sample.url));
    const form = new FormData();
    form.set("model", model);
    form.set("stress", "false");
    form.set("saliency", "false");
    form.set("sample_ids", sample.id);
    await send(form);
  }

  async function send(form: FormData) {
    setBusy(true);
    setError("");
    try {
      const body = await predict(form);
      setRow(body.results[0]);
    } catch (err) {
      setRow(null);
      setError(err instanceof Error ? err.message : "Scoring failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="layout two">
      <section className="card raised">
        <h2>Image</h2>
        <div className="row-actions" role="group" aria-label="Model">
          <button type="button" className="btn" aria-pressed={model === "f1"} onClick={() => setModel("f1")}>F1 CLS</button>
          <button type="button" className="btn" aria-pressed={model === "f2"} onClick={() => setModel("f2")}>F2 MAC</button>
        </div>
        <div
          className={over ? "drop well over" : "drop well"}
          onDragOver={(event) => { event.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)}
          onDrop={(event) => {
            event.preventDefault();
            setOver(false);
            const file = event.dataTransfer.files?.[0];
            if (file) void runFile(file);
          }}
        >
          <strong>Drop an image here</strong>
          <span className="muted">JPEG, PNG or WebP, up to 10 MB. Paste works too.</span>
          <label className="btn">
            Choose an image file
            <input
              ref={input}
              className="file"
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void runFile(file);
              }}
            />
          </label>
        </div>
        <h2 style={{ marginTop: 16 }}>Try a sample</h2>
        <p className="muted">The known label is shown only after the estimate.</p>
        <div className="samples">
          {samples.map((sample, index) => (
            <button type="button" key={sample.id} onClick={() => void runSample(sample)} aria-label={`Try sample ${index + 1}`}>
              <img src={apiUrl(sample.url)} alt="" />
            </button>
          ))}
        </div>
        {busy ? <p>Scoring…</p> : null}
        {error ? (
          <p className="error" role="alert">
            {error}
            {" "}
            If this is the Vercel site, scoring needs the FastAPI server. Locally use run_ui.ps1.
          </p>
        ) : null}
      </section>
      <section>
        {row ? <Verdict row={row} preview={preview} /> : (
          <article className="card raised">
            <h2>Verdict</h2>
            <p className="muted">Add an image to see an estimate.</p>
            <p className="limit">This score is an uncalibrated estimate, not a probability of truth. The model was trained on one dataset of about 256 px face images and may fail on other generators, non-face images, or heavily edited photos.</p>
          </article>
        )}
      </section>
    </div>
  );
}
