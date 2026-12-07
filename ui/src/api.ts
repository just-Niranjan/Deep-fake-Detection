/** Local `npm run dev` leaves this empty so Vite proxies /api to 127.0.0.1:8000.
 * A production build calls the public Space unless VITE_API_BASE overrides it. */
const SPACE_ORIGIN = "https://sinjojo-deep-fake-detection.hf.space";
const fromEnv = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, "") || "";
const API_BASE = fromEnv || (import.meta.env.PROD ? SPACE_ORIGIN : "");

export function apiUrl(path: string): string {
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

export type Zone = "likely_fake" | "uncertain_leans_fake" | "likely_real";

export interface PredictRow {
  name: string;
  score: number;
  logit: number;
  zone: Zone;
  zone_label: string;
  meaning: string;
  limitation: string;
  thresholds: { balanced: number; strict: number };
  test_at_thresholds: {
    strict: { fpr: number | null; recall: number | null; note: string };
    balanced: { fpr: number | null; recall: number | null; note: string };
  };
  preprocess: {
    original_width: number;
    original_height: number;
    steps: string[];
    warnings: string[];
    crop_box: { left: number; top: number; width: number; height: number };
    native_like: boolean;
  };
  timings_ms: { total: number; infer: number; preprocess: number };
  stress: { conditions: { name: string; score: number; zone: Zone; zone_label: string }[]; unchanged: number; of: number } | null;
  saliency: { grid: number; delta: number[][]; note: string } | null;
  known_label: string | null;
  cache: string;
}

export interface Health {
  status: string;
  cpu_mode: boolean;
  gpu_name: string | null;
  models_loaded: string[];
  warmup: boolean;
}

export function metric(value: unknown): string {
  if (typeof value === "string") return value;
  if (typeof value !== "number" || !Number.isFinite(value)) return "not available";
  if (Number.isInteger(value) && Math.abs(value) > 1) return String(value);
  return value.toFixed(5);
}

export async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(apiUrl(path));
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(typeof body.detail === "string" ? body.detail : "Request failed");
  }
  return response.json() as Promise<T>;
}

export async function predict(form: FormData): Promise<{ model: string; cpu_mode: boolean; results: PredictRow[] }> {
  const response = await fetch(apiUrl("/api/predict"), { method: "POST", body: form });
  const body = await response.json().catch(() => ({ detail: response.statusText }));
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "Scoring failed");
  return body;
}

export function apiBase(): string {
  return API_BASE;
}
