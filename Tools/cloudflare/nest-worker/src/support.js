// POST /support/v1: a support report the user chose to send (Settings → Ещё → «Отчёт для поддержки» → «Отправить…»,
// SupportReport in SorokaMetrics). The app shows the returned code; the user names it when writing to the developer.
//
// Auth like /t/v1: X-Soroka-Auth = hex HMAC-SHA256(NEST_HMAC_KEY, `POST\n/support/v1\n${time}\n${hex SHA-256 of the
// body}`), User-Agent Soroka/<version>, X-Soroka-Time within ±MAX_SKEW (src/headers.js). The body is the report as
// UTF-8 text (≤ MAX_BODY), starting with its "# Soroka " title.
//
// Delivery: straight to Telegram, nothing is stored here. With the secrets TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID
// the Worker sends the report to that chat as a file (soroka-report-<code>.txt), captioned with the code, the title and
// the Mac line, and answers only once Telegram has it: 201 with the code, else 502 (503 without the secrets), so the
// app tells the user it was not sent and they can save the file instead. Telegram keeps it until the message is
// deleted. Nothing about the request (no IP, headers or User-Agent) goes along, bodies are never logged. A global rate
// limit (binding SUPPORT_LIMIT) keeps a leaked key from flooding the chat.

import { checkHeaders } from "./headers.js";

export const MAX_BODY = 4 * 1024 * 1024;
/** Crockford base32 without I, L, O, U: read aloud or retyped without mix-ups. */
const ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";

/** `7F3K-Q9WD`: 40 random bits. */
export function newCode() {
  const bytes = crypto.getRandomValues(new Uint8Array(8));
  const chars = [...bytes].map((b) => ALPHABET[b & 31]);
  return `${chars.slice(0, 4).join("")}-${chars.slice(4).join("")}`;
}

/** The report's title and Mac line for the notice's caption; "" when the report does not have them. */
export function summary(text) {
  const lines = text.split("\n", 400);
  const title = lines[0].replace(/^# /, "");
  const mac = lines.indexOf("## Mac");
  return [title, mac >= 0 ? lines[mac + 1] ?? "" : ""].filter(Boolean).join("\n");
}

/** The whole route; `auth(message, signature)` is the Worker's HMAC check. Never logs the body or the client. */
export async function handleSupport(request, env, url, auth) {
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
  let text;
  try {
    text = new TextDecoder("utf-8", { fatal: true }).decode(body);
  } catch {
    return new Response(null, { status: 400 });
  }
  if (!text.startsWith("# Soroka ")) return new Response(null, { status: 400 });
  if (!env.TELEGRAM_BOT_TOKEN || !env.TELEGRAM_CHAT_ID) return new Response(null, { status: 503 });
  if (env.SUPPORT_LIMIT && !(await env.SUPPORT_LIMIT.limit({ key: "support" })).success) {
    return new Response(null, { status: 429 });
  }

  const code = newCode();
  const form = new FormData();
  form.append("chat_id", env.TELEGRAM_CHAT_ID);
  form.append("caption", `Отчёт ${code}\n${summary(text)}`.slice(0, 1024));
  form.append("document", new Blob([body], { type: "text/plain" }), `soroka-report-${code}.txt`);
  let delivered = false;
  try {
    const answer = await fetch(`https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/sendDocument`, {
      method: "POST",
      body: form,
    });
    delivered = answer.ok && (await answer.json()).ok === true;
  } catch {
    delivered = false;
  }
  if (!delivered) return new Response(null, { status: 502 });
  return Response.json({ code }, { status: 201, headers: { "Cache-Control": "no-store" } });
}
