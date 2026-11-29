import { useCallback, useEffect, useMemo, useState } from "react";
import { CircleAlert, CloudSun, Droplets, Gauge, RefreshCw, Wind } from "lucide-react";
import {
  CITIES,
  CITY_COLOR,
  TRAINING_WARMUP_HOURS,
  coverage,
  fetchPayload,
  hourOf,
  latestByCity,
  mae,
  pivot,
  predictionErrors,
  rangeByCity,
  timeAgo,
  type Payload,
} from "./data";
import { CityLines, CompareBars, ForecastChart } from "./charts";

const REPO = "https://github.com/chrisF943/weather-pipeline";
const HOUR = 3_600_000;
const RANGES = [
  { label: "24h", hours: 24 },
  { label: "3d", hours: 72 },
  { label: "7d", hours: 168 },
] as const;

export default function App() {
  const [data, setData] = useState<Payload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [, tick] = useState(0);

  const load = useCallback(() => {
    setError(null);
    fetchPayload().then(setData).catch((e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    load();
    const refresh = setInterval(load, 5 * 60_000); // pipeline writes hourly
    const clock = setInterval(() => tick((n) => n + 1), 30_000); // keep "N min ago" honest
    return () => { clearInterval(refresh); clearInterval(clock); };
  }, [load]);

  return (
    <div className="page">
      <Header data={data} />
      <main className="content">
        {error && !data ? <LoadError message={error} onRetry={load} />
          : !data ? <Loading />
          : <Dashboard data={data} />}
      </main>
      <footer className="footer">
        <span>Data: OpenWeatherMap current observations, stored in Neon Postgres.</span>
        <span>Times shown in your local timezone.</span>
      </footer>
    </div>
  );
}

function Header({ data }: { data: Payload | null }) {
  const last = data?.observations.at(-1);
  const lastMs = last ? Date.parse(last.timestamp) : null;
  const ageMin = lastMs ? (Date.now() - lastMs) / 60_000 : null;
  const state = ageMin == null ? "idle" : ageMin < 90 ? "ok" : ageMin < 180 ? "late" : "stale";
  const nextRun = new Date(Math.ceil(Date.now() / HOUR) * HOUR);
  return (
    <header className="topbar">
      <div className="brand">
        <CloudSun size={22} strokeWidth={1.75} aria-hidden />
        <div>
          <h1>Weather Pipeline</h1>
          <p>Hourly observations for five cities, stored in Postgres and forecast by a gradient-boosted model.</p>
        </div>
      </div>
      <div className="topbar-right">
        {lastMs && (
          <div className={`status status-${state}`} title={new Date(lastMs).toLocaleString()}>
            <span className="dot" aria-hidden />
            <span>
              {state === "ok" ? "Live" : state === "late" ? "Delayed" : "Stale"} · updated {timeAgo(lastMs)}
              <span className="status-next"> · next run {nextRun.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" })}</span>
            </span>
          </div>
        )}
        <a className="button" href={REPO} target="_blank" rel="noreferrer">
          <GithubMark /> View source
        </a>
      </div>
    </header>
  );
}

function Dashboard({ data }: { data: Payload }) {
  const { observations: obs, predictions: preds, firstObservation } = data;
  const [range, setRange] = useState<number>(72);
  const [forecastCity, setForecastCity] = useState<string>("London");

  const now = Date.now();
  const latest = useMemo(() => latestByCity(obs), [obs]);
  const ranges24 = useMemo(() => rangeByCity(obs, now - 24 * HOUR), [obs, now]);
  const historyHours = firstObservation ? (now - Date.parse(firstObservation)) / HOUR : 0;
  const since = now - range * HOUR;

  const temps = useMemo(() => pivot(obs, "temperature_c", since), [obs, since]);
  const humidity = useMemo(() => pivot(obs, "humidity_pct", since), [obs, since]);
  const pressure = useMemo(() => pivot(obs, "pressure_hpa", since), [obs, since]);
  const wind = useMemo(() => pivot(obs, "wind_speed_mps", since), [obs, since]);
  const cov = useMemo(() => coverage(obs, firstObservation, 48), [obs, firstObservation]);
  const errors = useMemo(() => predictionErrors(obs, preds), [obs, preds]);

  const trainingEta = firstObservation
    ? Date.parse(firstObservation) + TRAINING_WARMUP_HOURS * HOUR
    : null;

  return (
    <>
      <section className="cities" aria-label="Latest readings">
        {CITIES.map((c) => (
          <CityCard key={c} city={c} obs={latest.get(c)} range={ranges24.get(c)} />
        ))}
      </section>

      <div className="grid grid-main">
        <Panel
          title="Temperature"
          note={historyHours < range ? historyNote(historyHours) : undefined}
          action={<RangeTabs value={range} onChange={setRange} />}
        >
          <Legend />
          <CityLines rows={temps} unit="°" spanHours={range} />
        </Panel>
        <CoveragePanel cov={cov} />
      </div>

      <div className="grid grid-main">
        <Panel
          title="Forecast vs actual"
          note="Model forecast for the next 24 hours against measured temperature."
          action={
            preds.length > 0 && (
              <select className="select" value={forecastCity} onChange={(e) => setForecastCity(e.target.value)}
                aria-label="City">
                {CITIES.map((c) => <option key={c}>{c}</option>)}
              </select>
            )
          }
        >
          {preds.length === 0
            ? <Warmup eta={trainingEta} what="Forecasts appear here once the model has trained." />
            : <ForecastChart color={CITY_COLOR[forecastCity]} rows={forecastRows(obs, preds, forecastCity, now)} />}
        </Panel>
        <AccuracyPanel errors={errors} eta={trainingEta} />
      </div>

      <div className="grid grid-three">
        <Panel title="Humidity (%)" icon={<Droplets size={16} aria-hidden />}>
          <CityLines rows={humidity} unit="%" height={180} spanHours={range} domain={[0, 100]} />
        </Panel>
        <Panel title="Pressure (hPa)" icon={<Gauge size={16} aria-hidden />}>
          <CityLines rows={pressure} unit=" hPa" axisUnit="" height={180} spanHours={range} />
        </Panel>
        <Panel title="Wind speed (m/s)" icon={<Wind size={16} aria-hidden />}>
          <CityLines rows={wind} unit=" m/s" axisUnit="" height={180} spanHours={range} domain={[0, "auto"]} />
        </Panel>
      </div>

      <div className="grid grid-main">
        <Panel title="Right now" note="Current temperature by city.">
          <CompareBars data={CITIES.flatMap((c) => {
            const o = latest.get(c);
            return o ? [{ city: c, temp: o.temperature_c, feels: o.feels_like_c }] : [];
          })} />
        </Panel>
        <HowItWorks />
      </div>
    </>
  );
}

function historyNote(hours: number) {
  const h = Math.max(1, Math.floor(hours));
  return `${h} ${h === 1 ? "hour" : "hours"} of history so far`;
}

function forecastRows(obs: Payload["observations"], preds: Payload["predictions"], city: string, now: number) {
  const rows = new Map<number, { t: number; actual?: number; forecast?: number }>();
  const from = now - 48 * HOUR;
  for (const o of obs) {
    if (o.city !== city) continue;
    const t = hourOf(o.timestamp);
    if (t >= from) rows.set(t, { ...rows.get(t), t, actual: o.temperature_c });
  }
  for (const p of preds) {
    if (p.city !== city) continue;
    const t = hourOf(p.predicted_for_timestamp);
    if (t >= from) rows.set(t, { ...rows.get(t), t, forecast: p.predicted_temperature });
  }
  return [...rows.values()].sort((a, b) => a.t - b.t);
}

function CityCard({ city, obs, range }: {
  city: string;
  obs?: Payload["observations"][number];
  range?: { lo: number; hi: number };
}) {
  return (
    <article className="card city" style={{ ["--series" as string]: CITY_COLOR[city] }}>
      <header className="city-head">
        <span className="swatch" aria-hidden />
        <h2>{city}</h2>
        {obs && <span className="city-age">{timeAgo(Date.parse(obs.timestamp))}</span>}
      </header>
      {obs ? (
        <>
          <div className="city-temp num">{obs.temperature_c.toFixed(1)}<span>°C</span></div>
          <div className="city-cond">{obs.weather_condition ?? "—"}</div>
          <dl className="city-stats">
            <div><dt>Feels like</dt><dd className="num">{obs.feels_like_c?.toFixed(1) ?? "—"}°</dd></div>
            <div><dt>Humidity</dt><dd className="num">{obs.humidity_pct ?? "—"}%</dd></div>
            <div><dt>Wind</dt><dd className="num">{obs.wind_speed_mps?.toFixed(1) ?? "—"} m/s</dd></div>
            <div><dt>24h range</dt><dd className="num">{range ? `${range.lo.toFixed(0)}° – ${range.hi.toFixed(0)}°` : "—"}</dd></div>
          </dl>
          {obs.anomaly_flag && <p className="flag"><CircleAlert size={14} aria-hidden /> Reading flagged as out of range</p>}
        </>
      ) : (
        <p className="muted">No reading yet.</p>
      )}
    </article>
  );
}

function CoveragePanel({ cov }: { cov: ReturnType<typeof coverage> }) {
  const pct = cov.expected ? (cov.covered / cov.expected) * 100 : null;
  const missing = cov.expected - cov.covered;
  return (
    <Panel
      title="Pipeline runs"
      note="One reading per city per hour, last 48 hours."
    >
      <div className="cov-summary">
        <div>
          <div className="big num">{pct == null ? "—" : `${pct.toFixed(pct === 100 ? 0 : 1)}%`}</div>
          <div className="muted">of expected readings landed</div>
        </div>
        <div>
          <div className={`big num ${missing > 0 ? "warn" : ""}`}>{missing}</div>
          <div className="muted">missed {missing === 1 ? "reading" : "readings"}</div>
        </div>
      </div>
      <div className="cov-grid" role="img"
        aria-label={`Hourly coverage: ${cov.covered} of ${cov.expected} readings landed`}>
        {CITIES.map((c) => (
          <div key={c} className="cov-row">
            <span className="cov-city">{c}</span>
            <div className="cov-cells" style={{ gridTemplateColumns: `repeat(${cov.hours.length}, 1fr)` }}>
              {cov.hours.map((t, i) => {
                const pending = i === cov.hours.length - 1 && !cov.cells[c].has(t);
                const state = cov.cells[c].has(t) ? "hit" : pending ? "pending" : "miss";
                return <span key={t} className={`cell ${state}`}
                  title={`${c} · ${new Date(t).toLocaleString(undefined, { weekday: "short", hour: "numeric" })} · ${state === "hit" ? "reading stored" : state === "pending" ? "run pending" : "missed"}`} />;
              })}
            </div>
          </div>
        ))}
      </div>
      <div className="cov-legend">
        <span><i className="cell hit" /> Stored</span>
        <span><i className="cell miss" /> Missed</span>
        <span><i className="cell pending" /> Pending</span>
      </div>
    </Panel>
  );
}

function AccuracyPanel({ errors, eta }: { errors: ReturnType<typeof predictionErrors>; eta: number | null }) {
  const overall = mae(errors);
  const byCity = CITIES.map((c) => ({ c, v: mae(errors.filter((e) => e.city === c)) }));
  return (
    <Panel title="Model accuracy" note="Mean absolute error of forecasts against measured temperature.">
      {overall == null ? (
        <Warmup eta={eta} what="Accuracy is scored once forecast hours have been measured." />
      ) : (
        <>
          <div className="big num">±{overall.toFixed(2)}°C</div>
          <div className="muted">average error over {errors.length} scored forecasts</div>
          <ul className="acc-list">
            {byCity.map(({ c, v }) => (
              <li key={c}>
                <span className="swatch" style={{ background: CITY_COLOR[c] }} aria-hidden />
                <span>{c}</span>
                <span className="num">{v == null ? "—" : `±${v.toFixed(2)}°`}</span>
              </li>
            ))}
          </ul>
        </>
      )}
    </Panel>
  );
}

function Warmup({ eta, what }: { eta: number | null; what: string }) {
  const remaining = eta ? Math.max(0, eta - Date.now()) : null;
  return (
    <div className="empty">
      <p className="empty-title">The model is still collecting history</p>
      <p>
        {what} Training needs about {TRAINING_WARMUP_HOURS / 24} days of hourly readings
        {eta && remaining! > 0 && <>, expected around <strong>{new Date(eta).toLocaleDateString(undefined, { weekday: "long", month: "short", day: "numeric" })}</strong></>}.
      </p>
    </div>
  );
}

function HowItWorks() {
  const steps = [
    ["Ingest", "GitHub Actions runs hourly and pulls current readings from OpenWeatherMap."],
    ["Clean", "Units, UTC timestamps, deduplication and out-of-range flags."],
    ["Store", "Upserted into Neon Postgres, so reruns never duplicate a reading."],
    ["Train", "Two gradient-boosted models forecast 6 and 24 hours ahead from lag and calendar features."],
    ["Predict", "Next-24h forecasts are written back and scored here against what actually happened."],
  ];
  return (
    <Panel title="How it works">
      <ol className="steps">
        {steps.map(([name, text]) => (
          <li key={name}><strong>{name}</strong><span>{text}</span></li>
        ))}
      </ol>
    </Panel>
  );
}

function Panel({ title, note, icon, action, children }: {
  title: string;
  note?: string;
  icon?: React.ReactNode;
  action?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section className="card panel">
      <header className="panel-head">
        <div>
          <h2>{icon}{title}</h2>
          {note && <p className="muted">{note}</p>}
        </div>
        {action}
      </header>
      {children}
    </section>
  );
}

function RangeTabs({ value, onChange }: { value: number; onChange: (h: number) => void }) {
  return (
    <div className="tabs" role="tablist" aria-label="Time range">
      {RANGES.map((r) => (
        <button key={r.label} role="tab" aria-selected={value === r.hours}
          className={value === r.hours ? "tab active" : "tab"} onClick={() => onChange(r.hours)}>
          {r.label}
        </button>
      ))}
    </div>
  );
}

function Legend() {
  return (
    <ul className="legend">
      {CITIES.map((c) => (
        <li key={c}><span className="swatch" style={{ background: CITY_COLOR[c] }} aria-hidden />{c}</li>
      ))}
    </ul>
  );
}

function Loading() {
  return (
    <div className="loading" aria-busy="true" aria-label="Loading data">
      <section className="cities">{CITIES.map((c) => <div key={c} className="card skeleton" style={{ height: 200 }} />)}</section>
      <div className="grid grid-main">
        <div className="card skeleton" style={{ height: 360 }} />
        <div className="card skeleton" style={{ height: 360 }} />
      </div>
    </div>
  );
}

function LoadError({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <div className="card empty error">
      <p className="empty-title">Couldn't reach the database</p>
      <p>{message}. The pipeline keeps running; this page just failed to load its data.</p>
      <button className="button" onClick={onRetry}><RefreshCw size={16} aria-hidden /> Try again</button>
    </div>
  );
}

// lucide-react dropped brand marks; this is GitHub's published mark path.
function GithubMark() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden>
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  );
}
