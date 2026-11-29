import type { Config } from "@netlify/functions";

// GitHub's own `schedule` trigger is best-effort and dropped most hourly runs
// on this repo, so Netlify's scheduler starts the workflow instead. GITHUB_TOKEN
// is a fine-grained token scoped to this repo with Actions: read and write.
const DISPATCH_URL =
  "https://api.github.com/repos/chrisF943/weather-pipeline/actions/workflows/pipeline.yml/dispatches";

export default async () => {
  const res = await fetch(DISPATCH_URL, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${process.env.GITHUB_TOKEN}`,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
    },
    body: JSON.stringify({ ref: "main" }),
  });
  if (res.status !== 204) {
    console.error(`workflow dispatch failed: ${res.status} ${await res.text()}`);
  }
};

export const config: Config = { schedule: "@hourly" };
