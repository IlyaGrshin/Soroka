#!/bin/zsh
# Uploads a release made by Tools/release.sh to the public R2 bucket `soroka-tail` (custom domain
# https://soroka-tail.<SOROKA_HOST_DOMAIN>): the DMG first, appcast.xml last, so the feed never points at a missing file.
# Uses wrangler's OAuth login (`npx wrangler login`); no keys are stored or printed.
#
# usage: Tools/publish.sh <version> [--dry-run]
set -euo pipefail

version=${1:?usage: Tools/publish.sh <version> [--dry-run]}
dry=0; [[ ${2:-} == --dry-run ]] && dry=1
root=${0:A:h:h}
cd "$root"
source Tools/lib.sh
BUCKET=soroka-tail
domain=$(host_domain)
dmg=dist/updates/Soroka-$version.dmg
[[ -f $dmg ]] || dmg=dist/Soroka-$version.dmg
appcast=dist/updates/appcast.xml

[[ -f $dmg ]] || { echo "no DMG for $version — run Tools/release.sh $version"; exit 1; }
xcrun stapler validate "$dmg" >/dev/null 2>&1 || { echo "$dmg is not notarized/stapled — refusing to publish"; exit 1; }
[[ -f $appcast ]] || { echo "no $appcast (made by release.sh when the Sparkle key exists) — refusing to publish"; exit 1; }
grep -q "Soroka-$version.dmg" "$appcast" || { echo "$appcast has no item for $version"; exit 1; }

put() {  # $1 = file, $2 = object key, $3 = content type, $4 = cache control
  local cmd=(npx --yes wrangler r2 object put "$BUCKET/$2" --file "$1" --content-type "$3" --cache-control "$4" --remote)
  if (( dry )); then print -r -- "would run: ${cmd[*]}"; else "${cmd[@]}"; fi
}

# DMGs never change once published (a new build gets a new version); the feed must refresh quickly.
put "$dmg" "Soroka-$version.dmg" application/x-apple-diskimage "public, max-age=31536000, immutable"
# Release notes (sparkle:releaseNotesLink in the appcast item), before the feed that links to them: Soroka-<ver>.md is
# Russian, Soroka-<ver>.en.md English (generate_appcast links it with xml:lang="en").
for notes in dist/updates/Soroka-$version.{md,html} dist/updates/Soroka-$version.*.{md,html}(N); do
  [[ $notes == *.md ]] && type="text/markdown; charset=utf-8" || type="text/html; charset=utf-8"
  [[ -f $notes ]] && put "$notes" "${notes:t}" "$type" "public, max-age=300"
done
put "$appcast" appcast.xml application/xml "public, max-age=300"

(( dry )) && exit 0
echo "published: https://soroka-tail.$domain/Soroka-$version.dmg"
echo "download:  https://soroka.$domain/download  (latest stable, Tools/cloudflare/site-worker)"
echo "feed:      https://soroka-tail.$domain/appcast.xml"
if command -v curl >/dev/null; then
  curl -fsI "https://soroka-tail.$domain/appcast.xml" >/dev/null && echo "feed reachable" || echo "warning: feed not reachable yet"
fi
