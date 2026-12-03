import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CITIES, CITY_COLOR, type WideRow } from "./data";

const AXIS = { stroke: "#94a3b8", fontSize: 12, tickLine: false, axisLine: false } as const;
const GRID = <CartesianGrid stroke="#eef2f6" vertical={false} />;

const fmtHour = (t: number, spanHours: number) =>
  new Date(t).toLocaleString(undefined, spanHours > 30
    ? { month: "short", day: "numeric", hour: "numeric" }
    : { hour: "numeric" });

const fmtFull = (t: number) =>
  new Date(t).toLocaleString(undefined, { weekday: "short", hour: "numeric", minute: "2-digit" });

function TooltipBox({ active, payload, label, unit }: {
  active?: boolean;
  payload?: { name: string; value: number; color: string }[];
  label?: number;
  unit: string;
}) {
  if (!active || !payload?.length || label === undefined) return null;
  const rows = [...payload].filter((p) => p.value != null).sort((a, b) => b.value - a.value);
  return (
    <div className="tooltip">
      <div className="tooltip-time">{fmtFull(label)}</div>
      {rows.map((p) => (
        <div key={p.name} className="tooltip-row">
          <span className="swatch" style={{ background: p.color }} />
          <span>{p.name}</span>
          <span className="num">{p.value.toFixed(1)}{unit}</span>
        </div>
      ))}
    </div>
  );
}

export function CityLines({ rows, unit, axisUnit = unit, height = 280, spanHours, domain }: {
  rows: WideRow[];
  unit: string;
  /** Tick suffix; defaults to `unit`. Long units belong in the panel title. */
  axisUnit?: string;
  height?: number;
  spanHours: number;
  domain?: [number | string, number | string];
}) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: -8 }}>
        {GRID}
        <XAxis dataKey="t" type="number" scale="time" domain={["dataMin", "dataMax"]}
          tickFormatter={(t) => fmtHour(t, spanHours)} minTickGap={spanHours > 30 ? 72 : 40} {...AXIS} />
        <YAxis {...AXIS} width={48} domain={domain ?? ["auto", "auto"]}
          tickFormatter={(v) => `${Math.round(v)}${axisUnit}`} />
        <Tooltip content={<TooltipBox unit={unit} />} cursor={{ stroke: "#cbd5e1" }} />
        {CITIES.map((c) => (
          <Line key={c} dataKey={c} name={c} stroke={CITY_COLOR[c]} strokeWidth={2}
            dot={false} connectNulls={false} isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

export type ForecastRow = { t: number; actual?: number; f6?: number; f24?: number };

export function ForecastChart({ rows, color, now }: { rows: ForecastRow[]; color: string; now: number }) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <LineChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: -8 }}>
        {GRID}
        <XAxis dataKey="t" type="number" scale="time" domain={["dataMin", "dataMax"]}
          tickFormatter={(t) => fmtHour(t, 48)} minTickGap={72} {...AXIS} />
        <YAxis {...AXIS} width={48} tickFormatter={(v) => `${Math.round(v)}°`} domain={["auto", "auto"]} />
        <Tooltip content={<TooltipBox unit="°C" />} cursor={{ stroke: "#cbd5e1" }} />
        <ReferenceLine x={now} stroke="#94a3b8" strokeDasharray="2 3"
          label={{ value: "now", position: "insideTopRight", fontSize: 11, fill: "#64748b" }} />
        <Line dataKey="actual" name="Measured" stroke={color} strokeWidth={2.5} dot={false} isAnimationActive={false} />
        {/* Dots: a forecast is one point per run, so the newest (future) ones
            are isolated points that a line alone would never draw. */}
        <Line dataKey="f6" name="6h forecast" stroke="#0f172a" strokeWidth={1.5} strokeDasharray="5 4"
          dot={{ r: 3, fill: "#0f172a", strokeWidth: 0 }} connectNulls isAnimationActive={false} />
        <Line dataKey="f24" name="24h forecast" stroke="#94a3b8" strokeWidth={1.5} strokeDasharray="1 3"
          strokeLinecap="round" dot={{ r: 3, fill: "#94a3b8", strokeWidth: 0 }} connectNulls isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function CompareBars({ data }: { data: { city: string; temp: number; feels: number | null }[] }) {
  return (
    <ResponsiveContainer width="100%" height={240}>
      <BarChart data={data} layout="vertical" margin={{ top: 0, right: 40, bottom: 0, left: 8 }} barCategoryGap={10}>
        <CartesianGrid stroke="#eef2f6" horizontal={false} />
        <XAxis type="number" {...AXIS} tickFormatter={(v) => `${v}°`} />
        <YAxis type="category" dataKey="city" {...AXIS} width={76} stroke="#334155" />
        <Tooltip content={<CompareTip />} cursor={{ fill: "#f1f5f9" }} />
        <Bar dataKey="temp" radius={[0, 3, 3, 0]} isAnimationActive={false}
          label={{ position: "right", fontSize: 12, fill: "#334155", formatter: (v) => `${Number(v).toFixed(1)}°` }}>
          {data.map((d) => <Cell key={d.city} fill={CITY_COLOR[d.city]} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

function CompareTip({ active, payload }: {
  active?: boolean;
  payload?: { payload: { city: string; temp: number; feels: number | null } }[];
}) {
  const d = active ? payload?.[0]?.payload : undefined;
  if (!d) return null;
  return (
    <div className="tooltip">
      <div className="tooltip-time">{d.city}</div>
      <div className="tooltip-row"><span>Temperature</span><span className="num">{d.temp.toFixed(1)}°C</span></div>
      {d.feels != null && (
        <div className="tooltip-row"><span>Feels like</span><span className="num">{d.feels.toFixed(1)}°C</span></div>
      )}
    </div>
  );
}
