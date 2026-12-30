// node --test test/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createHmac, createHash } from "node:crypto";
import worker from "../src/index.js";
import { COUNTERS, MAKERS, MAX_COUNTS, RAM, dataPoints, validate } from "../src/android.js";

const sample = () => JSON.parse(readFileSync(new URL("./android-v1.json", import.meta.url)));
const KEY = "07".repeat(32);

function signed(body, path = "/t/android/v1", signedPath = path) {
  const time = Math.floor(Date.now() / 1000);
  const hash = createHash("sha256").update(body).digest("hex");
  const auth = createHmac("sha256", Buffer.from(KEY, "hex")).update(`POST\n${signedPath}\n${time}\n${hash}`).digest("hex");
  return new Request(`https://soroka-nest.example${path}`, { method: "POST", body,
    headers: { "User-Agent": "Soroka/0.1.6", "X-Soroka-Time": String(time), "X-Soroka-Auth": auth } });
}

function env() {
  const mac = [], android = [];
  return { mac, android, NEST_HMAC_KEY: KEY, TELEMETRY: { writeDataPoint: (p) => mac.push(p) }, TELEMETRY_ANDROID: { writeDataPoint: (p) => android.push(p) } };
}

test("the sample report is valid, with every known counter too", () => {
  assert.doesNotThrow(() => validate(sample()));
  assert.doesNotThrow(() => validate({ ...sample(), counts: Object.fromEntries(COUNTERS.map((c) => [c, 1])) }));
});

test("anything else is rejected", () => {
  const cases = [
    (p) => { p.user = "ilya"; },
    (p) => { p.model = "SM-S901B"; },
    (p) => { p.maker = "Ilya's phone"; },
    (p) => { p.version = "0.1.6 debug"; },
    (p) => { p.android = "36"; },
    (p) => { p.ram_gb = 7.3; },
    (p) => { p.schema = 2; },
    (p) => { p.period_days = 30; },
    (p) => { p.counts["dictation.привет"] = 1; },
    (p) => { p.counts["dictation.telegram"] = 1; },
    (p) => { p.counts["exception.java.io.IOException: /data/user/0/x"] = 1; },
    (p) => { p.counts["dictation.button"] = 0; },
    (p) => { p.counts["dictation.button"] = 1.5; },
    (p) => { for (let i = 0; i <= MAX_COUNTS; i++) p.counts[`exception.a.B${i}`] = 1; },
  ];
  for (const mutate of cases) {
    const p = sample();
    mutate(p);
    assert.throws(() => validate(p), undefined, mutate.toString());
  }
});

test("a signed report becomes rows of its own dataset", async () => {
  const e = env();
  const response = await worker.fetch(signed(JSON.stringify(sample())), e);
  assert.equal(response.status, 204);
  assert.equal(e.mac.length, 0);
  assert.equal(e.android.length, 1 + Object.keys(sample().counts).length);
  assert.equal(new Set(e.android.map((r) => r.indexes[0])).size, e.android.length);
  assert.deepEqual(e.android[0].doubles, [1, 1, 36, 8]);
});

test("a wrong path's signature, a bad body and a Mac report are refused", async () => {
  const e = env();
  assert.equal((await worker.fetch(signed(JSON.stringify(sample()), "/t/android/v1", "/t/v1"), e)).status, 404);
  assert.equal((await worker.fetch(signed("{"), e)).status, 400);
  assert.equal((await worker.fetch(signed(readFileSync(new URL("./report-v1.json", import.meta.url))), e)).status, 400);
  assert.equal(e.android.length, 0);
});

// The app may only count what the server knows: both lists are read from the sources, when the Android worktree is there.
test("the app and the server know the same names", { skip: !process.env.METRICS_KT }, () => {
  const kotlin = readFileSync(process.env.METRICS_KT, "utf8");
  const list = (name) => [...new RegExp(`val ${name} = \\w+\\(([^)]*)\\)`).exec(kotlin)[1].matchAll(/"([^"]+)"|(\d+)/g)].map((m) => m[1] ?? Number(m[2]));
  assert.deepEqual(list("COUNTERS").sort(), [...COUNTERS].sort());
  assert.deepEqual([...list("MAKERS"), "other"].sort(), [...MAKERS].sort());
  assert.deepEqual(list("RAM"), RAM);
});
