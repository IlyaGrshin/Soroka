// node --test test/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createHmac, createHash } from "node:crypto";
import worker from "../src/index.js";
import { COUNTERS, MAX_COUNTS, START_LIMITS, START_STAGES, validate } from "../src/ios.js";

const sample = () => JSON.parse(readFileSync(new URL("./ios-v1.json", import.meta.url)));
const KEY = "07".repeat(32);

function signed(body, path = "/t/ios/v1", signedPath = path) {
  const time = Math.floor(Date.now() / 1000);
  const hash = createHash("sha256").update(body).digest("hex");
  const auth = createHmac("sha256", Buffer.from(KEY, "hex")).update(`POST\n${signedPath}\n${time}\n${hash}`).digest("hex");
  return new Request(`https://soroka-nest.example${path}`, { method: "POST", body,
    headers: { "User-Agent": "Soroka/0.1.0", "X-Soroka-Time": String(time), "X-Soroka-Auth": auth } });
}

function env() {
  const android = [], ios = [];
  return { android, ios, NEST_HMAC_KEY: KEY, TELEMETRY_ANDROID: { writeDataPoint: (p) => android.push(p) }, TELEMETRY_IOS: { writeDataPoint: (p) => ios.push(p) } };
}

test("the sample report is valid, with every known counter too", () => {
  assert.doesNotThrow(() => validate(sample()));
  for (const c of COUNTERS) assert.doesNotThrow(() => validate({ ...sample(), counts: { [c]: 1 } }));
  assert.doesNotThrow(() => validate({ ...sample(), model: "other" }));
});

test("anything else is rejected", () => {
  const cases = [
    (p) => { p.user = "ilya"; },
    (p) => { p.model = "Ilya's iPhone"; },
    (p) => { p.counts["start.total.650"] = 1; },
    (p) => { p.version = "0.1.0"; },
    (p) => { p.ios = "27.3.1"; },
    (p) => { p.ios = 27; },
    (p) => { p.schema = 2; },
    (p) => { p.period_days = 30; },
    (p) => { p.counts["dictation.привет"] = 1; },
    (p) => { p.counts["dictation.telegram"] = 1; },
    (p) => { p.counts["crash.keyboard.5: Fatal error"] = 1; },
    (p) => { p.counts["crash.keyboard.5@1-2-3-4-5-6-7"] = 1; },
    (p) => { p.counts["dictation.keyboard"] = 0; },
    (p) => { p.counts["dictation.keyboard"] = 1.5; },
    (p) => { for (let i = 0; i <= MAX_COUNTS; i++) p.counts[`crash.app.5@${i}`] = 1; },
  ];
  for (const mutate of cases) {
    const p = sample();
    mutate(p);
    assert.throws(() => validate(p), undefined, mutate.toString());
  }
});

test("a signed report becomes rows of its own dataset", async () => {
  const e = env();
  assert.equal((await worker.fetch(signed(JSON.stringify(sample())), e)).status, 204);
  assert.equal(e.android.length, 0);
  assert.equal(e.ios.length, 1 + Object.keys(sample().counts).length);
  assert.equal(new Set(e.ios.map((r) => r.indexes[0])).size, e.ios.length);
  assert.deepEqual(e.ios[0].doubles, [1, 1]);
});

test("a wrong path's signature, a bad body and an Android report are refused", async () => {
  const e = env();
  assert.equal((await worker.fetch(signed(JSON.stringify(sample()), "/t/ios/v1", "/t/android/v1"), e)).status, 404);
  assert.equal((await worker.fetch(signed("{"), e)).status, 400);
  assert.equal((await worker.fetch(signed(readFileSync(new URL("./android-v1.json", import.meta.url))), e)).status, 400);
  assert.equal(e.ios.length, 0);
});

// The app may only count what the server knows: both lists are read from the sources, when the iPhone worktree is there.
test("the app and the server know the same names", { skip: !process.env.COUNTERS_SWIFT }, () => {
  const swift = readFileSync(process.env.COUNTERS_SWIFT, "utf8");
  const names = /static let names[^=]*= \[([^\]]*)\]/.exec(swift)[1];
  assert.deepEqual([...names.matchAll(/"([^"]+)"/g)].map((m) => m[1]).sort(), COUNTERS.filter((c) => !/^start\..*\./.test(c)).sort());
  assert.deepEqual(/static let startLimits = \[([^\]]*)\]/.exec(swift)[1].split(",").map(Number), START_LIMITS);
  const stages = /enum StartStage[^{]*\{([^}]*)\}/.exec(swift)[1];
  assert.deepEqual([...stages.matchAll(/^ *case (\w+)/gm)].map((m) => m[1]), START_STAGES);
});
