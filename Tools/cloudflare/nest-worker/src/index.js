// soroka-nest: serves model packs from the private R2 bucket only to the Soroka app.
//
// A request must carry
//   User-Agent:        Soroka/<version> …
//   X-Soroka-Time:     unix seconds (±MAX_SKEW = 300 s of now, src/headers.js)
//   X-Soroka-Auth:     hex HMAC-SHA256(NEST_HMAC_KEY, `${method}\n${path}\n${time}`)
// Everything else gets a bare 404, as if nothing were here. This keeps the packs off casual scrapers and stale
// links; it is not DRM — the key ships inside the app. Integrity is separate (signed manifest + per-pack hashes).
// Supports GET/HEAD and Range (resumable downloads).
//
// Four other routes, where the HMAC also covers the body hash and no IP, headers or bodies are logged:
// POST /t/v1, opt-in anonymous technical metrics (src/telemetry.js: strict schema, Analytics Engine),
// POST /t/android/v1 and /t/ios/v1, the same from Android (src/android.js) and the iPhone (src/ios.js), and
// POST /support/v1, a support report the user sent (src/support.js: forwarded to Telegram, answers with a code).

import { handleAndroid } from "./android.js";
import { checkHeaders } from "./headers.js";
import { handleIOS } from "./ios.js";
import { handleSupport } from "./support.js";
import { handleTelemetry } from "./telemetry.js";

export default {
  async fetch(request, env) {
    const notFound = () => new Response("Not found", { status: 404 });
    const url = new URL(request.url);
    const auth = async (message, signature) =>
      timingSafeEqual(await hmacHex(env.NEST_HMAC_KEY, message), signature.toLowerCase());
    if (request.method === "POST" && url.pathname === "/t/v1") return handleTelemetry(request, env, url, auth);
    if (request.method === "POST" && url.pathname === "/t/android/v1") return handleAndroid(request, env, url, auth);
    if (request.method === "POST" && url.pathname === "/t/ios/v1") return handleIOS(request, env, url, auth);
    if (request.method === "POST" && url.pathname === "/support/v1") return handleSupport(request, env, url, auth);
    if (request.method !== "GET" && request.method !== "HEAD") return notFound();

    const key = decodeURIComponent(url.pathname.replace(/^\/+/, ""));
    if (!key || key.includes("..")) return notFound();

    const time = checkHeaders(request);
    if (time === null) return notFound();

    const expected = await hmacHex(env.NEST_HMAC_KEY, `${request.method}\n${url.pathname}\n${time}`);
    if (!timingSafeEqual(expected, (request.headers.get("X-Soroka-Auth") || "").toLowerCase())) return notFound();

    const range = parseRange(request.headers.get("Range"));
    const object = request.method === "HEAD"
      ? await env.NEST.head(key)
      : await env.NEST.get(key, range ? { range } : {});
    if (!object) return notFound();

    const headers = new Headers();
    object.writeHttpMetadata(headers);
    headers.set("ETag", object.httpEtag);
    headers.set("Accept-Ranges", "bytes");
    headers.set("Cache-Control", "private, no-store");
    if (request.method === "HEAD") {
      headers.set("Content-Length", String(object.size));
      return new Response(null, { status: 200, headers });
    }
    if (range && object.range) {
      const start = object.range.offset ?? 0;
      const length = object.range.length ?? object.size - start;
      headers.set("Content-Range", `bytes ${start}-${start + length - 1}/${object.size}`);
      headers.set("Content-Length", String(length));
      return new Response(object.body, { status: 206, headers });
    }
    headers.set("Content-Length", String(object.size));
    return new Response(object.body, { status: 200, headers });
  },
};

function parseRange(header) {
  const m = /^bytes=(\d+)-(\d*)$/.exec(header || "");
  if (!m) return null;
  const offset = Number(m[1]);
  return m[2] ? { offset, length: Number(m[2]) - offset + 1 } : { offset };
}

async function hmacHex(hexKey, message) {
  if (!hexKey) return "";
  const keyBytes = new Uint8Array(hexKey.match(/../g).map((b) => parseInt(b, 16)));
  const key = await crypto.subtle.importKey("raw", keyBytes, { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const sig = await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(message));
  return [...new Uint8Array(sig)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function timingSafeEqual(a, b) {
  if (!a || a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}
