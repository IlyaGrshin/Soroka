// Headers every request to soroka-nest carries (NestSigner, Packages/SorokaKit/Sources/SorokaNest).

/** Allowed difference between X-Soroka-Time and now, in seconds. */
export const MAX_SKEW = 300;

/** `User-Agent: Soroka/<version>` and an `X-Soroka-Time` within MAX_SKEW of now: the time, else null. */
export function checkHeaders(request) {
  const ua = request.headers.get("User-Agent") || "";
  if (!/^Soroka\/\d/.test(ua)) return null;
  const time = Number(request.headers.get("X-Soroka-Time"));
  if (!Number.isFinite(time) || Math.abs(Date.now() / 1000 - time) > MAX_SKEW) return null;
  return time;
}
