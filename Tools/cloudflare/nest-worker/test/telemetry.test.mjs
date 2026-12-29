// node --test Tools/cloudflare/nest-worker/test/   (Node ≥ 20; no dependencies, no network)
// The same report-v1.json is decoded by the Swift tests (TelemetryTests.workerFixtureMatchesSchema), so the app's
// encoder and this validator are checked against one example.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createHmac, createHash } from "node:crypto";
import worker from "../src/index.js";
import { validate, dataPoints, LIMITS } from "../src/telemetry.js";

const sample = () => JSON.parse(readFileSync(new URL("./report-v1.json", import.meta.url)));
const KEY = "07".repeat(32);

function signedRequest(body, { key = KEY, time = Math.floor(Date.now() / 1000), ua = "Soroka/0.3.0" } = {}) {
  const hash = createHash("sha256").update(body).digest("hex");
  const auth = createHmac("sha256", Buffer.from(key, "hex")).update(`POST\n/t/v1\n${time}\n${hash}`).digest("hex");
  return new Request("https://soroka-nest.example/t/v1", {
    method: "POST",
    body,
    headers: { "User-Agent": ua, "X-Soroka-Time": String(time), "X-Soroka-Auth": auth, "Content-Type": "application/json" },
  });
}

function env() {
  const points = [];
  return { points, NEST_HMAC_KEY: KEY, TELEMETRY: { writeDataPoint: (p) => points.push(p) } };
}

test("the sample report is valid", () => {
  assert.doesNotThrow(() => validate(sample()));
});

test("unknown fields, free text and bad values are rejected", () => {
  const cases = [
    (p) => { p.machine.hostname = "ilya-mbp"; },
    (p) => { p.user = "ilya"; },
    (p) => { p.machine.model = "Ilya's MacBook"; },
    (p) => { p.machine.chip = "Apple M4 Pro C02XYZ"; },
    (p) => { p.app.channel = "nightly"; },
    (p) => { p.latency["dictation.e2e_ms[Привет]"] = { n: 1, p50: 1, p95: 1, max: 1 }; },
    (p) => { p.latency["whisper.encoder_ms"] = { n: 1, p50: 1, p95: 1, max: 1 }; },
    (p) => { p.latency["dictation.e2e_ms"].text = "hello"; },
    (p) => { p.latency["dictation.e2e_ms"].n = 0; },
    (p) => { p.shares["dictation.speculative_hit"].hits = 99; },
    (p) => { p.counts["typed words"] = 1; },
    (p) => { p.errors["dictation.SorokaError.audio /Users/x"] = 1; },
    (p) => { p.placement[0].asset = "/Users/ilya/model.aimodel"; },
    (p) => { p.placement[0].unit = "tpu"; },
    (p) => { p.usage.call_minutes = 37; },
    (p) => { p.packs.push({ id: "core", version: "x" }, { id: "en", version: "y" }); },
    (p) => { p.schema = 2; },
    (p) => { p.period_days = 30; },
    (p) => { for (let i = 0; i <= LIMITS.latency; i++) p.latency[`dictation.m${i}_ms`] = { n: 1, p50: 1, p95: 1, max: 1 }; },
  ];
  for (const mutate of cases) {
    const p = sample();
    mutate(p);
    assert.throws(() => validate(p), undefined, mutate.toString());
  }
});

test("rows: one per report, metric, share, count, error and placement; no request data", () => {
  const rows = dataPoints(validate(sample()), "r-1");
  assert.equal(rows.length, 1 + 3 + 1 + 4 + 1 + 2);
  rows.forEach((row, i) => {
    assert.ok(row.blobs.length <= 20 && row.doubles.length <= 20);
    assert.deepEqual(row.indexes, [`r-1:${i}`]); // one index per row: Analytics Engine samples a busy index
    assert.equal(row.blobs[13], "r-1");
  });
  const e2e = rows.find((r) => r.blobs[0] === "latency" && r.blobs[1] === "dictation.e2e_ms");
  assert.deepEqual(e2e.doubles, [48, 1, 23, 281, 640, 912]);
  const enc = rows.find((r) => r.blobs[1] === "asr.encoder_ms");
  assert.equal(enc.blobs[2], "gigaam_v3_e2e_rnnt@coreai:fp16_ane");
  const vad = rows.find((r) => r.blobs[0] === "placement" && r.blobs[2] === "cpu");
  assert.equal(vad.doubles[3], -1);
  assert.equal(rows[0].blobs[12], "core:5f1c2a,ru:9b0e77");
});

test("signed POST is stored; unsigned, stale, tampered or oversized ones are not", async () => {
  const body = JSON.stringify(sample());
  let e = env();
  let response = await worker.fetch(signedRequest(body), e);
  assert.equal(response.status, 204);
  assert.equal(e.points.length, 12);
  assert.ok(!JSON.stringify(e.points).includes("Soroka/0.3.0")); // no User-Agent stored

  e = env();
  response = await worker.fetch(signedRequest(body, { key: "08".repeat(32) }), e);
  assert.equal(response.status, 404);
  response = await worker.fetch(signedRequest(body, { time: Math.floor(Date.now() / 1000) - 3600 }), e);
  assert.equal(response.status, 404);
  response = await worker.fetch(signedRequest(body, { ua: "curl/8" }), e);
  assert.equal(response.status, 404);
  // Signature of one body, another body sent.
  const good = signedRequest(body);
  const tampered = new Request(good.url, { method: "POST", headers: good.headers, body: body.replace("281", "1") });
  response = await worker.fetch(tampered, e);
  assert.equal(response.status, 404);
  assert.equal(e.points.length, 0);

  const big = JSON.stringify({ ...sample(), pad: "x".repeat(17_000) });
  response = await worker.fetch(signedRequest(big), e);
  assert.equal(response.status, 413);
  const bad = JSON.stringify({ ...sample(), extra: 1 });
  response = await worker.fetch(signedRequest(bad), e);
  assert.equal(response.status, 400);
  assert.equal(e.points.length, 0);
});

test("model routes still refuse other methods", async () => {
  const response = await worker.fetch(new Request("https://soroka-nest.example/manifest/latest.json", { method: "POST" }), env());
  assert.equal(response.status, 404);
});

test("over the global rate limit: 429, nothing written", async () => {
  const e = { ...env(), TELEMETRY_LIMIT: { limit: async () => ({ success: false }) } };
  assert.equal((await worker.fetch(signedRequest(JSON.stringify(sample())), e)).status, 429);
  assert.equal(e.points.length, 0);
});
