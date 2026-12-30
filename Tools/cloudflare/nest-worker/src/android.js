// POST /t/android/v1: opt-in anonymous technical metrics from Soroka for Android (SorokaMobile/android, Metrics.kt, schema 1).
//
// Signed, limited and never logged like the Mac's (src/telemetry.js). One report is about a day of one phone: counters under
// names known here and the coarse kind of phone. No phone model, no exact time, no identifier; two reports can't be linked.
// A crash is the type of the exception and the place in Soroka's own code; its message is never sent.
//
// Storage: Workers Analytics Engine dataset `soroka_android` (binding TELEMETRY_ANDROID), one row per report + one per counter:
//   blob1 kind: report | count    blob2 counter's name    blob3 maker    blob4 Soroka version    blob5 report UUID (made here)
//   double1 count    double2 period, days (1…7)    double3 Android's API level    double4 RAM, GB (rounded up)

import { exactKeys, fail, int, map, oneOf, receive, str } from "./telemetry.js";

export const MAX_COUNTS = 60;
export const MAKERS = ["samsung", "xiaomi", "google", "huawei", "honor", "oppo", "realme", "oneplus", "vivo", "motorola", "nothing", "sony",
  "asus", "tecno", "infinix", "other"];
export const RAM = [2, 3, 4, 6, 8, 12, 16, 24];
export const COUNTERS = [
  "dictation.keyboard", "dictation.button", "dictation.empty",
  // From the end of the speech to its text: up to so many ms.
  "finish.200", "finish.500", "finish.1000", "finish.2000", "finish.5000", "finish.more",
  "error.microphone_start", "error.microphone_lost", "error.no_model", "error.model",
  "error.download_offline", "error.download_refused", "error.download_unavailable", "error.download_no_space", "error.download_damaged",
  "error.update", "crash.native", "crash.anr",
];
const EXCEPTION = /^exception\.[A-Za-z0-9_$.]{1,80}(@[A-Za-z0-9_$.<>-]{1,100}:[0-9]{1,6})?$/;
const VERSION = /^[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{1,2}$/;

/** Throws unless `p` is exactly a schema-1 report. */
export function validate(p) {
  exactKeys(p, ["schema", "period_days", "version", "maker", "android", "ram_gb", "counts"], [], "report");
  if (p.schema !== 1) fail("schema");
  int(p.period_days, "period_days", 1, 7);
  str(p.version, VERSION, "version");
  oneOf(p.maker, MAKERS, "maker");
  int(p.android, "android", 30, 99);
  oneOf(p.ram_gb, RAM, "ram_gb");
  map(p.counts, MAX_COUNTS, (key) => { if (!COUNTERS.includes(key) && !EXCEPTION.test(key)) fail("counter"); },
    (n) => int(n, "count", 1, 1e6), "counts");
  return p;
}

export function dataPoints(p, reportID) {
  const row = (kind, name, n) => ({ blobs: [kind, name, p.maker, p.version, reportID], doubles: [n, p.period_days, p.android, p.ram_gb] });
  return [row("report", "report", 1), ...Object.entries(p.counts).map(([key, n]) => row("count", key, n))]
    .map((r, i) => ({ indexes: [`${reportID}:${i}`], ...r }));
}

export const handleAndroid = (request, env, url, auth) => receive(request, env, url, auth, validate, dataPoints, env.TELEMETRY_ANDROID);
