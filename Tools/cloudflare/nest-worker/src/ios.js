// POST /t/ios/v1: opt-in anonymous technical metrics from Soroka for iPhone (SorokaMobile/ios, SorokaCounters, schema 1).
//
// Signed, limited and never logged like the Mac's (src/telemetry.js). One report is about a day of one iPhone: counters under
// names known here, the iPhone's model (the wait for the microphone depends on it) and iOS's version. No exact time, no
// identifier; two reports can't be linked.
// A crash is its signal and the offsets in Soroka's own code, read with the build's dSYM; iOS's description is never sent.
//
// Storage: Workers Analytics Engine dataset `soroka_ios` (binding TELEMETRY_IOS), one row per report + one per counter:
//   blob1 kind: report | count    blob2 counter's name    blob3 model    blob4 iOS version    blob5 Soroka version (build)
//   blob6 report UUID (made here)
//   double1 count    double2 period, days (1…7)

import { exactKeys, fail, int, map, receive, str } from "./telemetry.js";

export const MAX_COUNTS = 100;
// From the touch to the first sound, all of it and by stage: up to so many ms.
export const START_STAGES = ["total", "touch", "page", "capture", "sound"];
export const START_LIMITS = [100, 200, 300, 400, 500, 700, 1000, 1500, 2000, 3000, 5000];
export const COUNTERS = [
  "dictation.keyboard", "dictation.empty",
  // From the end of the speech to its text: up to so many ms.
  "finish.200", "finish.500", "finish.1000", "finish.2000", "finish.5000", "finish.more",
  "error.microphone_start", "error.microphone_lost", "error.no_model", "error.model",
  "error.download_offline", "error.download_refused", "error.download_unavailable", "error.download_no_space", "error.download_damaged",
  // The user gave up before the first sound.
  "start.cancelled",
  // iOS ended the keyboard in the middle of a dictation, most often for memory; a crash there counts here too.
  "crash.ended",
  ...START_STAGES.flatMap((stage) => [...START_LIMITS, "more"].map((limit) => `start.${stage}.${limit}`)),
];
const CRASH = /^crash\.(app|keyboard)\.[0-9]{1,2}(@[0-9]{1,10}(-[0-9]{1,10}){0,5})?$/;
const VERSION = /^[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{1,2} \([0-9]{1,5}\)$/;

/** Throws unless `p` is exactly a schema-1 report. */
export function validate(p) {
  exactKeys(p, ["schema", "period_days", "version", "model", "ios", "counts"], [], "report");
  if (p.schema !== 1) fail("schema");
  int(p.period_days, "period_days", 1, 7);
  str(p.version, VERSION, "version");
  str(p.ios, /^[0-9]{2}\.[0-9]{1,2}$/, "ios");
  str(p.model, /^(iPhone[0-9]{1,2},[0-9]{1,2}|other)$/, "model");
  map(p.counts, MAX_COUNTS, (key) => { if (!COUNTERS.includes(key) && !CRASH.test(key)) fail("counter"); },
    (n) => int(n, "count", 1, 1e6), "counts");
  return p;
}

export function dataPoints(p, reportID) {
  const row = (kind, name, n) => ({ blobs: [kind, name, p.model, p.ios, p.version, reportID], doubles: [n, p.period_days] });
  return [row("report", "report", 1), ...Object.entries(p.counts).map(([key, n]) => row("count", key, n))]
    .map((r, i) => ({ indexes: [`${reportID}:${i}`], ...r }));
}

export const handleIOS = (request, env, url, auth) => receive(request, env, url, auth, validate, dataPoints, env.TELEMETRY_IOS);
