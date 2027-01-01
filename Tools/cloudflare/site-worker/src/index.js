// soroka-site: the landing (public/, served as static assets) and https://soroka.ilyagrshn.com/download, which serves
// the latest DMG straight from the soroka-tail bucket and counts it (countDownload). The latest version is read from
// appcast.xml (the Sparkle feed Tools/publish.sh uploads last), so a new release is live here the moment it is
// published. No redirect: the file comes from this URL under its own name.

// Notes for releases the feed no longer lists or lists without notes in a language (changelog).
import archive from "./changelog-archive.json";

const TESTFLIGHT = "https://testflight.apple.com/join/vNyggeSd";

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
    if (previews[path] && PREVIEW_BOTS.test(request.headers.get("User-Agent") ?? "") && !url.searchParams.has("get")) return preview(path);
    if (path === "/android") return android(request, env);
    // The TestFlight public link. Temporary: it changes if the tester group is recreated, and goes with an App Store release.
    if (path === "/ios") return Response.redirect(TESTFLIGHT, 302);
    if (path !== "/download" && path !== "/download/beta") return env.ASSETS.fetch(request);

    const feed = await env.TAIL.get("appcast.xml");
    if (!feed) return new Response("No release yet", { status: 503 });
    const latest = latestItem(await feed.text(), path === "/download/beta");
    if (!latest) return new Response("No release yet", { status: 503 });

    const key = new URL(latest.url).pathname.replace(/^\/+/, "");
    return file(request, env, key, "application/x-apple-diskimage", latest.shortVersion, path === "/download/beta" ? "beta" : "stable");
  },
};

// What messengers and social networks show for a link that leads straight to TestFlight or to a file. In
// English for everyone: link-preview bots don't say what the reader's language is.
const previews = {
  "/ios": {
    title: "Soroka: offline dictation for iPhone",
    description: "A dictation keyboard: tap the microphone and speak, and the text appears in any app. "
      + "Speech is recognized on your iPhone, with no account and no internet. Beta on TestFlight.",
    image: "og-ios.jpg",
    alt: "The Soroka icon in a night sky with the words “Offline dictation for iPhone”",
    target: TESTFLIGHT,
    action: "Open in TestFlight",
  },
  "/android": {
    title: "Soroka: offline dictation for Android",
    description: "A dictation keyboard: tap the microphone and speak, and the text appears in any app. "
      + "Speech is recognized on your phone, with no account and no internet. Free.",
    image: "og-android.jpg",
    alt: "The Soroka icon in a night sky with the words “Offline dictation for Android”",
    // Past this page, also for a browser that looks like a bot (CUBOT phones).
    target: "/android?get",
    action: "Download APK",
  },
};

function preview(path) {
  const { title, description, image, alt, target, action } = previews[path];
  const site = "https://soroka.ilyagrshn.com";
  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title}</title>
<meta name="description" content="${description}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="Soroka">
<meta property="og:url" content="${site}${path}">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${description}">
<meta property="og:image" content="${site}/${image}">
<meta property="og:image:type" content="image/jpeg">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="${alt}">
<meta property="og:locale" content="en_US">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="/favicon.png" type="image/png">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<script>location.replace("${target}")</script>
</head>
<body><a href="${target}">${action}</a></body>
</html>`;
  return new Response(html, {
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Robots-Tag": "noindex",
      Vary: "User-Agent",
    },
  });
}

// The APK that Tools/android_release.sh published last, named by android/latest.json; the app looks for updates there too.
async function android(request, env) {
  const list = await env.TAIL.get("android/latest.json");
  if (!list) return new Response("No release yet", { status: 503 });
  const latest = await list.json();
  return file(request, env, `android/${latest.file}`, "application/vnd.android.package-archive", latest.versionName, "android");
}

// A release file from the bucket under this address.
async function file(request, env, key, type, version, channel) {
  const range = parseRange(request.headers.get("Range"));
  const object = request.method === "HEAD"
    ? await env.TAIL.head(key)
    : await env.TAIL.get(key, range ? { range } : {});
  if (!object) return new Response("Release file missing", { status: 502 });
  if (request.method === "GET" && !(range?.offset > 0) && !range?.suffix) countDownload(request, env, channel, version);

  const headers = new Headers({
    "Content-Type": type,
    "Content-Disposition": `attachment; filename="${key.split("/").pop()}"`,
    "Accept-Ranges": "bytes",
    // The name behind the address changes with each release; the file itself never does.
    "Cache-Control": "public, max-age=300",
    "X-Soroka-Version": version,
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
}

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

// A landing page with the current version under the download button (#version, labelled by its data-label) and the
// release notes under the first screen (#changelog, hidden until there are notes to show).
async function page(request, env) {
  const response = await env.ASSETS.fetch(request);
  const feed = response.ok ? await env.TAIL.get("appcast.xml") : null;
  if (!feed) return response;
  const xml = await feed.text();
  const version = latestItem(xml, false)?.shortVersion;
  const lang = new URL(request.url).pathname.startsWith("/en/") ? "en" : "ru";
  const releases = await changelog(xml, lang, env);
  const rewriter = new HTMLRewriter();
  if (version) {
    rewriter.on("#version", {
      element(el) {
        el.setInnerContent(`${el.getAttribute("data-label") ?? "Version"}\u00A0${version}`);
      },
    });
  }
  if (releases) {
    rewriter
      .on("#changelog", { element: (el) => el.removeAttribute("hidden") })
      .on("#releases", { element: (el) => el.setInnerContent(releases, { html: true }) });
  }
  return rewriter.transform(response);
}

// Every stable release with notes in the page's language, newest first, as HTML; null when there are none. The notes
// come from the feed (the item's sparkle:releaseNotesLink to Markdown: Soroka-<ver>.md is Russian, the xml:lang="en"
// one English; Tools/publish.sh uploads both) or from changelog-archive.json, which wins: releases the feed no longer
// lists or has no notes for in a language, and notes rewritten for this page. The feed's Markdown is what Sparkle shows:
// a "# Soroka <ver>" title (dropped, the version is the heading here), "- " items, plain lines as paragraphs.
async function changelog(xml, lang, env) {
  const feed = [];
  for (const [, item] of xml.matchAll(/<item>([\s\S]*?)<\/item>/g)) {
    if (/<sparkle:channel>/.test(item)) continue;
    const tag = (name) => new RegExp(`<sparkle:${name}>([^<]*)</sparkle:${name}>`).exec(item)?.[1];
    const links = item.matchAll(/<sparkle:releaseNotesLink(?:\s+xml:lang="([^"]*)")?>([^<]*)<\/sparkle:releaseNotesLink>/g);
    const link = [...links].find(([, linkLang]) => (linkLang ?? "ru") === lang)?.[2];
    const version = tag("shortVersionString");
    if (!link?.endsWith(".md") || !version || archive[version]?.[lang]) continue;
    const [, day, month, year] = /(\d{1,2}) (\w{3}) (\d{4})/.exec(/<pubDate>([^<]*)<\/pubDate>/.exec(item)?.[1] ?? "") ?? [];
    const m = MONTHS.indexOf(month);
    const date = m < 0 ? null : `${year}-${String(m + 1).padStart(2, "0")}-${day.padStart(2, "0")}`;
    feed.push({ version, date, key: new URL(link).pathname.slice(1) });
  }
  const notes = await Promise.all(feed.map(async ({ key }) => (await env.TAIL.get(key))?.text()));
  const releases = feed.map(({ version, date }, i) => ({ version, date, body: notes[i] && notesHTML(notes[i]) }));
  for (const [version, entry] of Object.entries(archive)) {
    const items = entry[lang];
    if (items) releases.push({ version, date: entry.date, body: `<ul>${items.map((t) => `<li>${escapeHTML(t)}</li>`).join("")}</ul>` });
  }
  const html = releases
    .filter(({ body }) => body)
    .sort((a, b) => compareVersions(b.version, a.version))
    .map(({ version, date, body }) => {
      const time = date ? `<time datetime="${date}">${releaseDate(date, lang)}</time>` : "";
      return `<article><h3>${escapeHTML(version)}</h3>${time}${body}</article>`;
    });
  return html.length ? html.join("") : null;
}

function notesHTML(markdown) {
  const html = [];
  let list = false;
  for (const line of markdown.split("\n").map((l) => l.trim())) {
    if (!line || line.startsWith("#")) continue;
    const item = /^[-*] (.*)$/.exec(line)?.[1];
    if (item !== undefined && !list) html.push("<ul>");
    if (item === undefined && list) html.push("</ul>");
    list = item !== undefined;
    html.push(list ? `<li>${inlineHTML(item)}</li>` : `<p>${inlineHTML(line)}</p>`);
  }
  if (list) html.push("</ul>");
  return html.join("");
}

// "0.2.10" after "0.2.9".
function compareVersions(a, b) {
  const pa = a.split(".").map(Number);
  const pb = b.split(".").map(Number);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const d = (pa[i] ?? 0) - (pb[i] ?? 0);
    if (d) return d;
  }
  return 0;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const MONTH_NAMES = {
  ru: ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"],
  en: ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
    "December"],
};

// "2026-11-03" → «3 ноября 2026» / "November 3, 2026". A feed date is the pubDate's own day, where it was published.
function releaseDate(iso, lang) {
  const [year, month, day] = iso.split("-").map(Number);
  const name = MONTH_NAMES[lang][month - 1];
  return lang === "en" ? `${name} ${day}, ${year}` : `${day} ${name} ${year}`;
}

function escapeHTML(text) {
  return text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

// One Analytics Engine row per download started (a resumed or partial request past byte 0 is the same download):
// blobs channel, version, country, the landing it came from ("ru" / "en" / "" for a direct link), "bot" for
// crawlers and link checkers. No IP, User-Agent or other request data is stored.
function countDownload(request, env, channel, version) {
  let from = "";
  try {
    const referer = new URL(request.headers.get("Referer") ?? "");
    if (referer.host === new URL(request.url).host) from = referer.pathname.startsWith("/en") ? "en" : "ru";
  } catch {}
  env.DOWNLOADS?.writeDataPoint({
    blobs: [
      channel,
      version,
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

// Escaped text with its [label](https://…) links; anything else stays text.
function inlineHTML(text) {
  return escapeHTML(text).replace(/\[([^\]]+)\]\((https:\/\/[^\s()"'<>]+)\)/g, '<a href="$2">$1</a>');
}
