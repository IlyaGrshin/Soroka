// POST /t/v1: opt-in anonymous technical metrics from the Soroka app (SorokaTelemetry, schema 1).
//
// Auth like the model routes, plus the body: X-Soroka-Auth = hex HMAC-SHA256(NEST_HMAC_KEY,
// `POST\n/t/v1\n${time}\n${hex SHA-256 of the body}`), User-Agent Soroka/<version>, X-Soroka-Time within ±MAX_SKEW (src/headers.js).
// The body (≤ 16 KB) must match the schema exactly: unknown fields, wrong types, free-form strings or too many entries
// → 400. Nothing about the request itself is stored: no IP (CF-Connecting-IP is never read), no headers, no
// User-Agent, no request time beyond what Analytics Engine stamps on each row; bodies are never logged.
//
// Storage: Workers Analytics Engine dataset `soroka_telemetry` (binding TELEMETRY), one row per report + one per
// metric / share / count / error / model placement. blob14 is a random UUID made here for each report (it only groups
// that report's rows; the app sends no identifier and nothing links two reports). index1 is that UUID plus the row
// number, unique per row: Analytics Engine samples rows written quickly into one index (one shared index per report
// kept about a quarter of them, `_sample_interval` 4). Column layout:
//   blob1  kind: report | latency | share | count | error | placement
//   blob2  name: metric key without the [variant] | counter | error code (<area>.<Type>.<case>) | asset file
//   blob3  latency/share: variant (engine) | placement: compute unit
//   blob4  placement: source (aotCache | aot | cache | jit)
//   blob5  Mac model (Mac16,10)    blob6  chip (Apple M4 Pro)   blob7  macOS (27.0.1)   blob8  macOS build
//   blob9  Soroka version          blob10 Soroka build          blob11 channel (release | beta | dev)
//   blob12 UI language (ru | en | other)                        blob13 report: packs "core:<ver>,ru:<ver>"
//   blob14 report UUID (rows of one report)
//   double1 RAM, GB (rounded)      double2 period, days (1…7)
//   report:    double3 dictations, double4 dictation minutes (bucket), double5 calls, double6 call minutes (bucket)
//   latency:   double3 n, double4 P50, double5 P95, double6 max   (ms, s, counts or factors as the key's suffix says)
//   share:     double3 n, double4 hits
//   count / error: double3 count
//   placement: double3 loads, double4 longest on-device preparation, ms (-1: all loads from a cache), double5 CPU bridge 0/1

import { checkHeaders } from "./headers.js";

export const MAX_BODY = 16 * 1024;
export const LIMITS = { latency: 140, shares: 30, counts: 40, errors: 20, placement: 16, packs: 3 };

const FAMILIES = ["dictation.", "asr.", "live.", "lid.", "mic.", "model.", "smart_turn.", "diarization.", "calls.",
  "insert.", "post.", "storage."];
const RE = {
  model: /^([A-Za-z]{2,16}[0-9]{1,3},[0-9]{1,3}|unknown)$/,
  chip: /^(Apple M[0-9]{1,2}( (Pro|Max|Ultra))?|unknown)$/,
  version: /^([0-9]{1,3}(\.[0-9]{1,3}){0,3}|unknown)$/,
  build: /^([0-9A-Za-z]{1,16}|unknown)$/,
  appVersion: /^([0-9]{1,3}(\.[0-9]{1,3}){0,3}(-[a-z]{1,8}[0-9]{0,3})?|unknown)$/,
  packVersion: /^[0-9A-Za-z._-]{1,64}$/,
  asset: /^[a-z0-9_.-]{1,96}$/,
  metric: /^[a-z0-9_]{1,24}\.[a-z0-9_]{1,48}(\[[A-Za-z0-9_.:@-]{1,80}\])?$/,
  error: /^[a-z]{1,16}\.[A-Za-z0-9_.-]{1,80}$/,
};
const ENUMS = {
  channel: ["release", "beta", "dev"],
  uiLanguage: ["ru", "en", "other"],
  unit: ["neuralEngine", "cpu", "gpu", "default"],
  source: ["aotCache", "aot", "cache", "jit"],
  pack: ["core", "ru", "en"],
  ram: [0, 8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512],
  dictationMinutes: [0, 1, 5, 15, 30, 60, 120, 240],
  callMinutes: [0, 15, 30, 60, 120, 240, 480, 960],
};
const MAX_VALUE = 1e7;

class Invalid extends Error {}

export function fail(what) { throw new Invalid(what); }
function isObject(v) { return v !== null && typeof v === "object" && !Array.isArray(v); }

export function exactKeys(obj, required, optional = [], where = "") {
  if (!isObject(obj)) fail(`${where}: object expected`);
  for (const key of Object.keys(obj)) {
    if (!required.includes(key) && !optional.includes(key)) fail(`${where}: unknown field`);
  }
  for (const key of required) if (!(key in obj)) fail(`${where}: missing field`);
}

export function str(v, re, where) {
  if (typeof v !== "string" || !re.test(v)) fail(`${where}: bad string`);
  return v;
}

export function oneOf(v, list, where) {
  if (!list.includes(v)) fail(`${where}: not allowed`);
  return v;
}

export function int(v, where, min = 0, max = MAX_VALUE) {
  if (!Number.isInteger(v) || v < min || v > max) fail(`${where}: bad integer`);
  return v;
}

function num(v, where) {
  if (typeof v !== "number" || !Number.isFinite(v) || v < 0 || v > MAX_VALUE) fail(`${where}: bad number`);
  return v;
}

export function map(obj, limit, keyCheck, valueCheck, where) {
  if (!isObject(obj)) fail(`${where}: object expected`);
  const entries = Object.entries(obj);
  if (entries.length > limit) fail(`${where}: too many entries`);
  for (const [key, value] of entries) {
    keyCheck(key);
    valueCheck(value);
  }
  return entries;
}

function metricKey(key) {
  if (!RE.metric.test(key) || !FAMILIES.some((f) => key.startsWith(f))) fail("metric key");
}

/** Throws `Invalid` unless `p` is exactly a schema-1 report. */
export function validate(p) {
  exactKeys(p, ["schema", "period_days", "machine", "app", "packs", "latency", "shares", "counts", "usage", "placement",
    "errors"], [], "report");
  if (p.schema !== 1) fail("schema");
  int(p.period_days, "period_days", 1, 7);

  const m = p.machine;
  exactKeys(m, ["model", "chip", "ram_gb", "macos", "macos_build", "ui_language"], [], "machine");
  str(m.model, RE.model, "machine.model");
  str(m.chip, RE.chip, "machine.chip");
  oneOf(m.ram_gb, ENUMS.ram, "machine.ram_gb");
  str(m.macos, RE.version, "machine.macos");
  str(m.macos_build, RE.build, "machine.macos_build");
  oneOf(m.ui_language, ENUMS.uiLanguage, "machine.ui_language");

  exactKeys(p.app, ["version", "build", "channel"], [], "app");
  str(p.app.version, RE.appVersion, "app.version");
  str(p.app.build, RE.build, "app.build");
  oneOf(p.app.channel, ENUMS.channel, "app.channel");

  if (!Array.isArray(p.packs) || p.packs.length > LIMITS.packs) fail("packs");
  for (const pack of p.packs) {
    exactKeys(pack, ["id", "version"], [], "pack");
    oneOf(pack.id, ENUMS.pack, "pack.id");
    str(pack.version, RE.packVersion, "pack.version");
  }

  map(p.latency, LIMITS.latency, metricKey, (v) => {
    exactKeys(v, ["n", "p50", "p95", "max"], [], "latency");
    int(v.n, "latency.n", 1);
    num(v.p50, "latency.p50");
    num(v.p95, "latency.p95");
    num(v.max, "latency.max");
  }, "latency");
  map(p.shares, LIMITS.shares, metricKey, (v) => {
    exactKeys(v, ["n", "hits"], [], "share");
    int(v.n, "share.n", 1);
    int(v.hits, "share.hits", 0, v.n);
  }, "shares");
  map(p.counts, LIMITS.counts, metricKey, (v) => int(v, "count", 1), "counts");
  map(p.errors, LIMITS.errors, (k) => str(k, RE.error, "error key"), (v) => int(v, "error", 1), "errors");

  const u = p.usage;
  exactKeys(u, ["dictations", "dictation_minutes", "calls", "call_minutes"], [], "usage");
  int(u.dictations, "usage.dictations");
  oneOf(u.dictation_minutes, ENUMS.dictationMinutes, "usage.dictation_minutes");
  int(u.calls, "usage.calls");
  oneOf(u.call_minutes, ENUMS.callMinutes, "usage.call_minutes");

  if (!Array.isArray(p.placement) || p.placement.length > LIMITS.placement) fail("placement");
  for (const item of p.placement) {
    exactKeys(item, ["asset", "unit", "source", "loads", "cpu_bridge"], ["prepare_ms"], "placement");
    str(item.asset, RE.asset, "placement.asset");
    oneOf(item.unit, ENUMS.unit, "placement.unit");
    oneOf(item.source, ENUMS.source, "placement.source");
    int(item.loads, "placement.loads", 1);
    if (typeof item.cpu_bridge !== "boolean") fail("placement.cpu_bridge");
    if ("prepare_ms" in item) num(item.prepare_ms, "placement.prepare_ms");
  }
  return p;
}

/** Analytics Engine rows for a validated report (see the column layout above). */
export function dataPoints(p, reportID) {
  const m = p.machine;
  const common = [m.model, m.chip, m.macos, m.macos_build, p.app.version, p.app.build, p.app.channel, m.ui_language];
  const base = [m.ram_gb, p.period_days];
  const row = (kind, name, b3, b4, doubles, b13 = "") => ({
    blobs: [kind, name, b3, b4, ...common, b13, reportID],
    doubles: [...base, ...doubles],
  });
  const split = (key) => {
    const i = key.indexOf("[");
    return i < 0 ? [key, ""] : [key.slice(0, i), key.slice(i + 1, -1)];
  };
  const u = p.usage;
  const rows = [row("report", "report", "", "", [u.dictations, u.dictation_minutes, u.calls, u.call_minutes],
    p.packs.map((x) => `${x.id}:${x.version}`).join(","))];
  for (const [key, v] of Object.entries(p.latency)) {
    const [name, variant] = split(key);
    rows.push(row("latency", name, variant, "", [v.n, v.p50, v.p95, v.max]));
  }
  for (const [key, v] of Object.entries(p.shares)) {
    const [name, variant] = split(key);
    rows.push(row("share", name, variant, "", [v.n, v.hits]));
  }
  for (const [key, n] of Object.entries(p.counts)) rows.push(row("count", key, "", "", [n]));
  for (const [code, n] of Object.entries(p.errors)) rows.push(row("error", code, "", "", [n]));
  for (const x of p.placement) {
    rows.push(row("placement", x.asset, x.unit, x.source, [x.loads, x.prepare_ms ?? -1, x.cpu_bridge ? 1 : 0]));
  }
  return rows.map((r, i) => ({ indexes: [`${reportID}:${i}`], ...r }));
}

export const handleTelemetry = (request, env, url, auth) => receive(request, env, url, auth, validate, dataPoints, env.TELEMETRY);

/** The whole route; `auth(message, signature)` is the Worker's HMAC check. Never logs the body or the client. */
export async function receive(request, env, url, auth, validate, dataPoints, dataset) {
  const notFound = () => new Response("Not found", { status: 404 });
  const time = checkHeaders(request);
  if (time === null) return notFound();
  const declared = Number(request.headers.get("Content-Length") || "0");
  if (declared > MAX_BODY) return new Response(null, { status: 413 });
  const body = new Uint8Array(await request.arrayBuffer());
  if (body.length === 0 || body.length > MAX_BODY) return new Response(null, { status: 413 });
  const bodyHash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", body))]
    .map((b) => b.toString(16).padStart(2, "0")).join("");
  if (!(await auth(`POST\n${url.pathname}\n${time}\n${bodyHash}`, request.headers.get("X-Soroka-Auth") || ""))) {
    return notFound();
  }
  let report;
  try {
    report = validate(JSON.parse(new TextDecoder().decode(body)));
  } catch {
    return new Response(null, { status: 400 });
  }
  if (!dataset) return new Response(null, { status: 503 });
  if (env.TELEMETRY_LIMIT && !(await env.TELEMETRY_LIMIT.limit({ key: "telemetry" })).success) {
    return new Response(null, { status: 429 });
  }
  const reportID = crypto.randomUUID();
  for (const point of dataPoints(report, reportID)) dataset.writeDataPoint(point);
  return new Response(null, { status: 204, headers: { "Cache-Control": "no-store" } });
}
