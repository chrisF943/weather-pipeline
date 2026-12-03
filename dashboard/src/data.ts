export type Observation = {
  city: string;
  timestamp: string;
  temperature_c: number;
  feels_like_c: number | null;
  humidity_pct: number | null;
  pressure_hpa: number | null;
  wind_speed_mps: number | null;
  weather_condition: string | null;
  anomaly_flag: boolean;
};

export type Prediction = {
  city: string;
  predicted_for_timestamp: string;
  predicted_temperature: number;
  lead_hours: number;
  model_version: string;
  generated_at: string;
};

export type Payload = {
  observations: Observation[];
  predictions: Prediction[];
  firstObservation: string | null;
  servedAt: string;
};

export const CITIES = ["Tokyo", "London", "New York", "Sydney", "Cairo"] as const;

export const CITY_COLOR: Record<string, string> = {
  Tokyo: "#2563eb",
  London: "#7c3aed",
  "New York": "#0d9488",
  Sydney: "#ea580c",
  Cairo: "#db2777",
};

const HOUR = 3_600_000;

// The model needs ~3 days of hourly history (24h lags + 24h targets + a
// validation split) before it trains; see CLAUDE.md.
export const TRAINING_WARMUP_HOURS = 72;

export async function fetchPayload(): Promise<Payload> {
  const res = await fetch("/api/data");
  if (!res.ok) throw new Error(`Data request failed (${res.status})`);
  return res.json();
}

/** Same bucketing the model uses: readings snap to the nearest hour. */
export const hourOf = (iso: string) => Math.round(Date.parse(iso) / HOUR) * HOUR;

export function latestByCity(obs: Observation[]): Map<string, Observation> {
  const out = new Map<string, Observation>();
  for (const o of obs) out.set(o.city, o); // obs arrive sorted by time
  return out;
}

export function rangeByCity(obs: Observation[], sinceMs: number) {
  const out = new Map<string, { lo: number; hi: number }>();
  for (const o of obs) {
    if (Date.parse(o.timestamp) < sinceMs) continue;
    const r = out.get(o.city);
    out.set(o.city, r
      ? { lo: Math.min(r.lo, o.temperature_c), hi: Math.max(r.hi, o.temperature_c) }
      : { lo: o.temperature_c, hi: o.temperature_c });
  }
  return out;
}

export type WideRow = { t: number } & Record<string, number | null>;

/** Pivot observations to one row per hour with a column per city. */
export function pivot(
  obs: Observation[],
  field: keyof Observation,
  sinceMs: number,
): WideRow[] {
  const rows = new Map<number, WideRow>();
  for (const o of obs) {
    const t = hourOf(o.timestamp);
    if (t < sinceMs) continue;
    const row = rows.get(t) ?? ({ t } as WideRow);
    row[o.city] = o[field] as number | null;
    rows.set(t, row);
  }
  return [...rows.values()].sort((a, b) => a.t - b.t);
}

export type Coverage = {
  hours: number[];
  cells: Record<string, Set<number>>;
  expected: number;
  covered: number;
};

/** Which of the last `windowHours` hours have a reading, per city. */
export function coverage(obs: Observation[], firstObs: string | null, windowHours: number): Coverage {
  const now = Math.floor(Date.now() / HOUR) * HOUR;
  const start = Math.max(now - (windowHours - 1) * HOUR, firstObs ? hourOf(firstObs) : now);
  const hours: number[] = [];
  for (let t = start; t <= now; t += HOUR) hours.push(t);
  const cells: Record<string, Set<number>> = {};
  for (const c of CITIES) cells[c] = new Set();
  for (const o of obs) {
    const t = hourOf(o.timestamp);
    if (t >= start) cells[o.city]?.add(t);
  }
  // The current hour only counts once its run has had time to land.
  const scored = Date.now() - now > 20 * 60_000 ? hours : hours.slice(0, -1);
  const expected = scored.length * CITIES.length;
  const covered = scored.reduce((n, t) => n + CITIES.filter((c) => cells[c].has(t)).length, 0);
  return { hours, cells, expected, covered };
}

export const LEADS = [6, 24] as const;

/** A scored forecast, plus the "no change" baseline for the same target:
 * the temperature measured when the forecast was made. */
export type ErrorPoint = { city: string; t: number; lead: number; error: number; baselineError: number };

/** Pair each forecast with the measured temperature at its target hour. Only
 * forecasts whose baseline reading also exists are kept, so model and baseline
 * are always scored on exactly the same hours. */
export function predictionErrors(obs: Observation[], preds: Prediction[]): ErrorPoint[] {
  const actual = new Map<string, number>();
  for (const o of obs) actual.set(`${o.city}|${hourOf(o.timestamp)}`, o.temperature_c);
  const out: ErrorPoint[] = [];
  for (const p of preds) {
    const t = hourOf(p.predicted_for_timestamp);
    const a = actual.get(`${p.city}|${t}`);
    const then = actual.get(`${p.city}|${t - p.lead_hours * HOUR}`);
    if (a === undefined || then === undefined) continue;
    out.push({ city: p.city, t, lead: p.lead_hours, error: p.predicted_temperature - a, baselineError: then - a });
  }
  return out;
}

export function accuracyByLead(points: ErrorPoint[]) {
  return LEADS.map((lead) => {
    const ps = points.filter((p) => p.lead === lead);
    const avg = (f: (p: ErrorPoint) => number) =>
      ps.length ? ps.reduce((s, p) => s + Math.abs(f(p)), 0) / ps.length : null;
    return { lead, n: ps.length, model: avg((p) => p.error), baseline: avg((p) => p.baselineError) };
  });
}

export function timeAgo(ms: number): string {
  const min = Math.round((Date.now() - ms) / 60_000);
  if (min < 1) return "just now";
  if (min < 60) return `${min} min ago`;
  const h = Math.floor(min / 60);
  return h < 48 ? `${h} h ago` : `${Math.floor(h / 24)} days ago`;
}
