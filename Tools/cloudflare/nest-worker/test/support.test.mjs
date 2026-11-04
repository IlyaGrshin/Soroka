// node --test Tools/cloudflare/nest-worker/test/   (Node ≥ 20; no dependencies, no network: Telegram is stubbed)
import { test } from "node:test";
import assert from "node:assert/strict";
import { createHmac, createHash } from "node:crypto";
import worker from "../src/index.js";
import { MAX_BODY, newCode, summary } from "../src/support.js";

const KEY = "07".repeat(32);
const REPORT = "# Soroka 0.2.11 support report, 2026-11-04 15:30\n\n## Note\nНе вставляет текст\n\n"
  + "## Mac\nMac16,10, Apple M4 Pro, 48 GB\nmacOS 27.0.1 (27A100), interface ru\n\n## Log (0 lines)\n";

function signedRequest(body, { key = KEY, time = Math.floor(Date.now() / 1000), path = "/support/v1" } = {}) {
  const bytes = typeof body === "string" ? Buffer.from(body) : body;
  const hash = createHash("sha256").update(bytes).digest("hex");
  const auth = createHmac("sha256", Buffer.from(key, "hex")).update(`POST\n${path}\n${time}\n${hash}`).digest("hex");
  return new Request(`https://soroka-nest.example${path}`, {
    method: "POST",
    body: bytes,
    headers: { "User-Agent": "Soroka/0.2.11", "X-Soroka-Time": String(time), "X-Soroka-Auth": auth },
  });
}

function env({ allowed = true } = {}) {
  return {
    NEST_HMAC_KEY: KEY,
    TELEGRAM_BOT_TOKEN: "t",
    TELEGRAM_CHAT_ID: "42",
    SUPPORT_LIMIT: { limit: async () => ({ success: allowed }) },
  };
}

/** Runs `body` with fetch replaced by a Telegram that answers `answer()`; returns what was sent to it. */
async function withTelegram(answer, body) {
  const sent = [];
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => { sent.push({ url, form: init.body }); return answer(); };
  try {
    await body();
  } finally {
    globalThis.fetch = realFetch;
  }
  return sent;
}

const accepted = () => Response.json({ ok: true, result: {} });

test("codes are 8 unambiguous characters", () => {
  for (let i = 0; i < 200; i++) assert.match(newCode(), /^[0-9A-HJKMNP-TV-Z]{4}-[0-9A-HJKMNP-TV-Z]{4}$/);
});

test("a signed report goes to Telegram as a file, captioned with the code, title and Mac line", async () => {
  assert.equal(summary(REPORT), "Soroka 0.2.11 support report, 2026-11-04 15:30\nMac16,10, Apple M4 Pro, 48 GB");
  let response;
  const sent = await withTelegram(accepted, async () => { response = await worker.fetch(signedRequest(REPORT), env()); });
  assert.equal(response.status, 201);
  const { code } = await response.json();
  assert.equal(sent.length, 1);
  assert.equal(sent[0].url, "https://api.telegram.org/bott/sendDocument");
  assert.equal(sent[0].form.get("chat_id"), "42");
  assert.equal(sent[0].form.get("caption"), `Отчёт ${code}\n${summary(REPORT)}`);
  const file = sent[0].form.get("document");
  assert.equal(file.name, `soroka-report-${code}.txt`);
  assert.equal(await file.text(), REPORT);
});

test("when Telegram does not take it, the app hears it was not sent", async () => {
  const answers = [
    () => new Response(JSON.stringify({ ok: false, description: "Unauthorized" }), { status: 401 }),
    () => Response.json({ ok: false }),
    () => { throw new TypeError("network"); },
  ];
  for (const answer of answers) {
    let response;
    await withTelegram(answer, async () => { response = await worker.fetch(signedRequest(REPORT), env()); });
    assert.equal(response.status, 502);
  }
  const { TELEGRAM_BOT_TOKEN, ...unconfigured } = env();
  const sent = await withTelegram(accepted, async () => {
    assert.equal((await worker.fetch(signedRequest(REPORT), unconfigured)).status, 503);
  });
  assert.equal(sent.length, 0);
});

test("unsigned, stale, foreign or oversized bodies never reach Telegram", async () => {
  const cases = [
    [signedRequest(REPORT, { key: "08".repeat(32) }), 404],
    [signedRequest(REPORT, { time: Math.floor(Date.now() / 1000) - 3600 }), 404],
    [signedRequest("hello"), 400],
    [signedRequest(Buffer.from([0x23, 0x20, 0xff, 0xfe])), 400],
    [signedRequest("# Soroka " + "x".repeat(MAX_BODY)), 413],
    [signedRequest(""), 413],
  ];
  const tampered = signedRequest(REPORT);
  cases.push([new Request(tampered.url, { method: "POST", body: REPORT + "x", headers: tampered.headers }), 404]);
  const sent = await withTelegram(accepted, async () => {
    for (const [request, status] of cases) assert.equal((await worker.fetch(request, env())).status, status);
  });
  assert.equal(sent.length, 0);
});

test("over the rate limit nothing is sent", async () => {
  const sent = await withTelegram(accepted, async () => {
    assert.equal((await worker.fetch(signedRequest(REPORT), env({ allowed: false }))).status, 429);
  });
  assert.equal(sent.length, 0);
});
