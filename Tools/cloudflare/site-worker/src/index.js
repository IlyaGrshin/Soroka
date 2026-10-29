// soroka-site: the landing (public/, served as static assets) and https://soroka.ilyagrshn.com/download, which serves
// the latest DMG straight from the soroka-tail bucket and counts it (countDownload). The latest version is read from
// appcast.xml (the Sparkle feed Tools/publish.sh uploads last), so a new release is live here the moment it is
// published. No redirect: the file comes from this URL under its own name.

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD" } });
    }
    if (url.pathname === "/" && prefersEnglish(request)) {
      return new Response(null, {
        status: 302,
        headers: { Location: "/en/", "Cache-Control": "private, no-store", Vary: "Accept-Language, Cookie" },
      });
    }
    if (url.pathname === "/" || url.pathname === "/en/") return page(request, env);
    const path = url.pathname.replace(/\/+$/, "") || "/";
    if (path !== "/download" && path !== "/download/beta") return env.ASSETS.fetch(request);

    const feed = await env.TAIL.get("appcast.xml");
    if (!feed) return new Response("No release yet", { status: 503 });
    const latest = latestItem(await feed.text(), path === "/download/beta");
    if (!latest) return new Response("No release yet", { status: 503 });

    const key = new URL(latest.url).pathname.replace(/^\/+/, "");
    const range = parseRange(request.headers.get("Range"));
    const object = request.method === "HEAD"
      ? await env.TAIL.head(key)
      : await env.TAIL.get(key, range ? { range } : {});
    if (!object) return new Response("Release file missing", { status: 502 });
    if (request.method === "GET" && !(range?.offset > 0) && !range?.suffix) countDownload(request, env, path, latest);

    const headers = new Headers({
      "Content-Type": "application/x-apple-diskimage",
      "Content-Disposition": `attachment; filename="${key.split("/").pop()}"`,
      "Accept-Ranges": "bytes",
      // The name behind /download changes with each release; the DMG itself never does.
      "Cache-Control": "public, max-age=300",
      "X-Soroka-Version": latest.shortVersion,
      // The file is not a page: kept out of search results.
      "X-Robots-Tag": "noindex",
      ETag: object.httpEtag,
    });
    if (range && object.range) {
      const { offset, length } = object.range;
      headers.set("Content-Range", `bytes ${offset}-${offset + length - 1}/${object.size}`);
      headers.set("Content-Length", String(length));
      return new Response(object.body, { status: 206, headers });
    }
    headers.set("Content-Length", String(object.size));
    return new Response(request.method === "HEAD" ? null : object.body, { status: 200, headers });
  },
};

// Languages whose readers get the Russian page at /. A visitor whose browser asks for none of them is sent to /en/,
// unless they picked a language with the switch in the corner (the `lang` cookie, set by landing.js), or they are in
// a country where Russian is read (plenty of Mac users there keep the system in English). No Accept-Language
// (crawlers) means no redirect, so / stays indexable; neither do link-preview bots, so a link shared in a Russian
// chat previews in Russian. /en/ is never redirected.
const RUSSIAN_READERS = new Set(["ru", "be", "kk"]);
const RUSSIAN_READING_COUNTRIES = new Set(["RU", "BY", "KZ"]);
const PREVIEW_BOTS =
  /bot|crawler|spider|preview|facebookexternalhit|vkShare|WhatsApp|Discordbot|Slack|TelegramBot|SkypeUriPreview/i;

function prefersEnglish(request) {
  const chosen = /(?:^|;\s*)lang=(ru|en)(?:;|$)/.exec(request.headers.get("Cookie") ?? "")?.[1];
  if (chosen) return chosen === "en";
  if (RUSSIAN_READING_COUNTRIES.has(request.cf?.country)) return false;
  if (PREVIEW_BOTS.test(request.headers.get("User-Agent") ?? "")) return false;
  const header = request.headers.get("Accept-Language");
  if (!header) return false;
  return !header.split(",").some((part) => {
    const [tag, ...params] = part.trim().toLowerCase().split(";");
    const q = params.map((p) => /^\s*q=([\d.]+)\s*$/.exec(p)?.[1]).find(Boolean);
    return RUSSIAN_READERS.has(tag.split("-")[0]) && (q === undefined || Number(q) > 0);
  });
}

// A landing page with the current version under the download button (#version, labelled by its data-label).
async function page(request, env) {
  const response = await env.ASSETS.fetch(request);
  const feed = response.ok ? await env.TAIL.get("appcast.xml") : null;
  const version = feed && latestItem(await feed.text(), false)?.shortVersion;
  if (!version) return response;
  return new HTMLRewriter()
    .on("#version", {
      element(el) {
        el.setInnerContent(`${el.getAttribute("data-label") ?? "Version"}\u00A0${version}`);
      },
    })
    .transform(response);
}

// One Analytics Engine row per download started (a resumed or partial request past byte 0 is the same download):
// blobs channel, version, country, the landing it came from ("ru" / "en" / "" for a direct link), "bot" for
// crawlers and link checkers. No IP, User-Agent or other request data is stored.
function countDownload(request, env, path, latest) {
  let from = "";
  try {
    const referer = new URL(request.headers.get("Referer") ?? "");
    if (referer.host === new URL(request.url).host) from = referer.pathname.startsWith("/en") ? "en" : "ru";
  } catch {}
  env.DOWNLOADS?.writeDataPoint({
    blobs: [
      path === "/download/beta" ? "beta" : "stable",
      latest.shortVersion,
      request.cf?.country ?? "",
      from,
      PREVIEW_BOTS.test(request.headers.get("User-Agent") ?? "") ? "bot" : "",
    ],
    doubles: [1],
    indexes: [crypto.randomUUID()],
  });
}

// Highest sparkle:version among the feed's items; beta-channel items only when `includeBeta`.
function latestItem(xml, includeBeta) {
  let best = null;
  for (const [, item] of xml.matchAll(/<item>([\s\S]*?)<\/item>/g)) {
    const channel = /<sparkle:channel>([^<]*)<\/sparkle:channel>/.exec(item)?.[1];
    if (channel && !includeBeta) continue;
    const enclosure = /<enclosure\b[^>]*>/.exec(item)?.[0];
    if (!enclosure) continue;
    const attr = (name) => new RegExp(`${name}="([^"]*)"`).exec(enclosure)?.[1];
    const tag = (name) => new RegExp(`<sparkle:${name}>([^<]*)</sparkle:${name}>`).exec(item)?.[1];
    const url = attr("url");
    const version = Number(tag("version") ?? attr("sparkle:version"));
    if (!url || !Number.isFinite(version)) continue;
    if (!best || version > best.version) {
      best = { url, version, shortVersion: tag("shortVersionString") ?? attr("sparkle:shortVersionString") ?? "" };
    }
  }
  return best;
}

// "bytes=a-b" / "bytes=a-" / "bytes=-n" → R2 range; anything else → whole file.
function parseRange(header) {
  const m = /^bytes=(\d*)-(\d*)$/.exec(header ?? "");
  if (!m || (m[1] === "" && m[2] === "")) return null;
  if (m[1] === "") return { suffix: Number(m[2]) };
  const offset = Number(m[1]);
  return m[2] === "" ? { offset } : { offset, length: Number(m[2]) - offset + 1 };
}
