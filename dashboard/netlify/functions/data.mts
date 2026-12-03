import { neon } from "@neondatabase/serverless";
import type { Config } from "@netlify/functions";

// DATABASE_URL here is the read-only `dashboard_reader` role, never the owner.
const sql = neon(process.env.DATABASE_URL!);

// The UI's longest range is 7 days; 14 leaves room for forecast-vs-actual
// history without shipping the whole table to every visitor.
const WINDOW = "14 days";

export default async () => {
  try {
    const [observations, predictions, [first]] = await Promise.all([
      sql`SELECT city, timestamp, temperature_c, feels_like_c, humidity_pct,
                 pressure_hpa, wind_speed_mps, weather_condition, anomaly_flag
          FROM weather_observations
          WHERE timestamp > now() - ${WINDOW}::interval
          ORDER BY timestamp`,
      // lead_hours IS NULL marks rows from before forecasts were horizon-correct.
      sql`SELECT city, predicted_for_timestamp, predicted_temperature,
                 lead_hours, model_version, generated_at
          FROM weather_predictions
          WHERE lead_hours IS NOT NULL
            AND predicted_for_timestamp > now() - ${WINDOW}::interval
          ORDER BY predicted_for_timestamp`,
      sql`SELECT min(timestamp) AS first_observation FROM weather_observations`,
    ]);
    return Response.json(
      {
        observations,
        predictions,
        firstObservation: first?.first_observation ?? null,
        servedAt: new Date().toISOString(),
      },
      { headers: { "Cache-Control": "public, max-age=60" } },
    );
  } catch (err) {
    console.error(err);
    return Response.json({ error: "database unavailable" }, { status: 502 });
  }
};

export const config: Config = { path: "/api/data" };
