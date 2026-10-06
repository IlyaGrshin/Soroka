// soroka-site: https://soroka.ilyagrshn.com/download serves the latest DMG straight from the soroka-tail bucket.
// The latest version is read from appcast.xml (the Sparkle feed Tools/publish.sh uploads last), so a new release is
// live here the moment it is published. No redirect: the file comes from this URL under its own name.

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD" } });
    }
    const path = url.pathname.replace(/\/+$/, "") || "/";
    if (path === "/") return Response.redirect(`${url.origin}/download`, 302);
    if (path !== "/download" && path !== "/download/beta") return new Response("Not found", { status: 404 });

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

    const headers = new Headers({
      "Content-Type": "application/x-apple-diskimage",
      "Content-Disposition": `attachment; filename="${key.split("/").pop()}"`,
      "Accept-Ranges": "bytes",
      // The name behind /download changes with each release; the DMG itself never does.
      "Cache-Control": "public, max-age=300",
      "X-Soroka-Version": latest.shortVersion,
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
