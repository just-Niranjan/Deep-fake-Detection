import { lazy, Suspense, useEffect, useState, type KeyboardEvent } from "react";
import { getJson, type Health } from "./api";
import Detect from "./Detect";
import { Gallery } from "./About";
import { BatchPane } from "./Batch";

const Results = lazy(() => import("./Results"));

const TABS = [
  ["detect", "Detect"],
  ["batch", "Batch"],
  ["results", "Model and results"],
] as const;

type Tab = (typeof TABS)[number][0] | "gallery";

function initialTab(): Tab {
  const hash = window.location.hash.replace("#", "");
  if (hash === "gallery" || TABS.some(([id]) => id === hash)) return hash as Tab;
  return "detect";
}

export default function App() {
  const [tab, setTab] = useState<Tab>(initialTab);
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    const saved = localStorage.getItem("dinomac-theme");
    if (saved === "light" || saved === "dark") return saved;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });
  const [health, setHealth] = useState<Health | null>(null);
  const [model, setModel] = useState("f1");

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("dinomac-theme", theme);
  }, [theme]);

  useEffect(() => {
    let stop = false;
    const tick = () => {
      getJson<Health>("/api/health")
        .then((body) => { if (!stop) setHealth(body); })
        .catch(() => { if (!stop) setHealth(null); });
    };
    tick();
    const timer = window.setInterval(tick, 4000);
    return () => { stop = true; window.clearInterval(timer); };
  }, []);

  function onTabKey(event: KeyboardEvent) {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
    event.preventDefault();
    const ids = TABS.map(([id]) => id);
    const index = ids.indexOf(tab as (typeof ids)[number]);
    const next = event.key === "ArrowRight" ? (index + 1) % ids.length : (index - 1 + ids.length) % ids.length;
    const id = ids[next];
    setTab(id);
    window.location.hash = id;
    document.getElementById(`tab-${id}`)?.focus();
  }

  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <div className="app">
        <header className="top">
          <div>
            <h1>DINO-MAC Detector</h1>
            <p className="lede">A local estimate of whether a face image looks real or fake. The number is an uncalibrated score from one dataset.</p>
            {health?.cpu_mode ? <span className="badge">CPU mode</span> : null}
            {health && health.status !== "ready" ? <p className="muted">Models are still loading.</p> : null}
            {!health ? (
              <p className="error" role="status">
                Detector API is not connected. This Vercel page is UI only. Run the model server locally with{" "}
                <code>run_ui.ps1</code> or set <code>VITE_API_BASE</code> to a public API.
              </p>
            ) : null}
          </div>
          <button
            type="button"
            className="btn"
            aria-label="Toggle color theme"
            aria-pressed={theme === "dark"}
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          >
            {theme === "dark" ? "Dark theme" : "Light theme"}
          </button>
        </header>
        <div className="tabs" role="tablist" aria-label="Sections" onKeyDown={onTabKey}>
          {TABS.map(([id, label]) => (
            <button
              key={id}
              id={`tab-${id}`}
              type="button"
              className="tab"
              role="tab"
              aria-selected={tab === id}
              aria-controls={`panel-${id}`}
              tabIndex={tab === id ? 0 : -1}
              onClick={() => { setTab(id); window.location.hash = id; }}
            >
              {label}
            </button>
          ))}
        </div>
        <main id="main">
          <div role="tabpanel" id="panel-detect" hidden={tab !== "detect"}>
            {tab === "detect" ? <Detect model={model} setModel={setModel} /> : null}
          </div>
          <div role="tabpanel" id="panel-batch" hidden={tab !== "batch"}>
            {tab === "batch" ? <BatchPane /> : null}
          </div>
          <div role="tabpanel" id="panel-results" hidden={tab !== "results"}>
            {tab === "results" ? (
              <Suspense fallback={<p>Loading the results view…</p>}>
                <Results />
              </Suspense>
            ) : null}
          </div>
          {tab === "gallery" ? <Gallery /> : null}
        </main>
      </div>
    </>
  );
}
