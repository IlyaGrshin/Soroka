#!/bin/zsh
# Privacy gate for a built Soroka.app. Networking is allowed in exactly two places:
#   - the embedded Sparkle.framework (update checks of SUFeedURL);
#   - the app binary's URLSession to SorokaModelsURL only — the soroka-nest host of the same domain as the feed;
#     signed requests without identifiers:
#       GET/HEAD manifest/latest.json(.sig), packs/<version>/<pack>.aea.NNN   (SorokaDelivery: model packs)
#       POST t/v1   (SorokaTelemetry: opt-in technical metrics, only after the user agreed, at most once a day)
#     The t/v1 body is JSON schema 1 and nothing else (SorokaTelemetry/TelemetryPayload.swift; the Worker rejects
#     anything more): schema, period_days; machine{model, chip, ram_gb, macos, macos_build, ui_language};
#     app{version, build, channel}; packs[{id, version}]; latency{<metric>: {n, p50, p95, max}}; shares{<metric>:
#     {n, hits}}; counts{<metric>: n}; usage{dictations, dictation_minutes, calls, call_minutes} (bucketed);
#     placement[{asset, unit, source, loads, cpu_bridge, prepare_ms}]; errors{<area>.<Type>.<case>: n}.
#     Never: text, audio, keystrokes, app/window/document names, exact timestamps, user/host names, serials, IDs.
# Fails if
#   - any other Mach-O in the bundle references networking APIs, or links Network/CFNetwork;
#   - the app binary references anything beyond URLSession (sockets, Network.framework, WebSocket, NSURLConnection…);
#   - the app binary contains an http(s) URL literal other than the models host (hosts come from Info.plist);
#   - the app binary names an endpoint path on the models host other than t/v1 (a new endpoint must be added here);
#   - SorokaModelsURL is not https://soroka-nest.<domain> with the feed's <domain>;
#   - Contents/Frameworks holds anything besides Sparkle.framework that does networking;
#   - Sparkle.framework is signed by a different team than the app;
#   - Info.plist lets Sparkle send the system profile (SUEnableSystemProfiling must be NO) or uses a non-https feed.
# usage: Bench/scripts/privacy_audit.sh path/to/Soroka.app
set -euo pipefail
app=${1:?usage: privacy_audit.sh Soroka.app}
app=${app%/}
info="$app/Contents/Info.plist"
exe=$(/usr/libexec/PlistBuddy -c "Print :CFBundleExecutable" "$info")
bin="$app/Contents/MacOS/$exe"
sparkle="$app/Contents/Frameworks/Sparkle.framework"
pattern='URLSession|NSURLConnection|nw_connection|nw_endpoint|NWConnection|NWListener|_socket$|_connect$|_sendto$|CFSocket|CFStreamCreatePairWithSocket|WebSocket'
# The app binary may use URLSession (model downloads) but nothing lower-level and no WebSocket/stream tasks.
app_pattern='NSURLConnection|nw_connection|nw_endpoint|NWConnection|NWListener|_socket$|_connect$|_sendto$|CFSocket|CFStreamCreatePairWithSocket|WebSocket|StreamTask|URLSessionUpload|NSURLSessionUpload'
fail=0

check_macho() {  # $1 = Mach-O file, $2 = pattern; prints offending symbols / links
  local f=$1 hits linked
  hits=$(nm -u "$f" 2>/dev/null | grep -E "${2:-$pattern}" || true)
  linked=$(otool -L "$f" 2>/dev/null | tail -n +2 | grep -E "Network\.framework|CFNetwork\.framework" || true)
  if [[ -n "$hits" || -n "$linked" ]]; then
    echo "FAIL: networking references in ${f#$app/}"
    [[ -n "$hits" ]] && echo "$hits" | sed 's/^/    /'
    [[ -n "$linked" ]] && echo "$linked" | sed 's/^/    /'
    return 1
  fi
}

# 1. Every Mach-O outside Sparkle.framework: the app binary (and its Debug dylib) with the URLSession allowance,
#    any helper, other framework or dylib with none.
count=0
while IFS= read -r -d '' f; do
  [[ "$f" == "$sparkle"/* ]] && continue
  [[ $(file -b "$f") == *Mach-O* ]] || continue
  count=$((count + 1))
  if [[ "$f" == "$bin" || "$f" == "$bin.debug.dylib" ]]; then
    check_macho "$f" "$app_pattern" || fail=1
  else
    check_macho "$f" || fail=1
  fi
done < <(find "$app" -type f -print0)

# 1b. Models host: https://soroka-nest.<domain of the update feed>, and no other URL literal in the app binary.
models=$(/usr/libexec/PlistBuddy -c "Print :SorokaModelsURL" "$info" 2>/dev/null || echo "")
feed_domain=$(/usr/libexec/PlistBuddy -c "Print :SUFeedURL" "$info" 2>/dev/null | sed -E 's#^https://[^.]+\.([^/]+)/.*#\1#')
if [[ "$models" != "https://soroka-nest.$feed_domain" ]]; then
  echo "FAIL: SorokaModelsURL must be https://soroka-nest.$feed_domain (is: '$models')"; fail=1
fi
for f in "$bin" "$bin.debug.dylib"; do
  [[ -f "$f" ]] || continue
  urls=$(strings -a "$f" | grep -oE "https?://[A-Za-z0-9._~:/?#@!\$&'()*+,;=%-]+" | sort -u \
    | grep -vE "^https?://(www\.)?apple\.com/DTDs/" | grep -vxF "$models" || true)
  if [[ -n "$urls" ]]; then
    echo "FAIL: URL literals in ${f#$app/} (only the models host may appear):"; echo "$urls" | sed 's/^/    /'; fail=1
  fi
done

# 1c. Endpoints on the models host besides the model paths: only the telemetry path t/v1.
for f in "$bin" "$bin.debug.dylib"; do
  [[ -f "$f" ]] || continue
  endpoints=$(strings -a "$f" | grep -oxE "/?t/v[0-9]+" | sort -u | tr '\n' ' ' | sed 's/ $//' || true)
  if [[ -n "$endpoints" && "$endpoints" != "t/v1" ]]; then
    echo "FAIL: unexpected endpoint paths in ${f#$app/}: $endpoints (only t/v1 is allowed)"; fail=1
  fi
done

# 2. The app binary may link Sparkle only as the embedded @rpath framework.
other=$(otool -L "$bin" | tail -n +2 | sed -E 's/^[[:space:]]+//; s/ \(compatibility.*$//' | grep -vE "^(/usr/lib/|/System/Library/|@rpath/Sparkle\.framework/|@rpath/$exe\.debug\.dylib$)" || true)
if [[ -n "$other" ]]; then
  echo "FAIL: unexpected linked libraries in $exe:"; echo "$other" | sed 's/^/    /'; fail=1
fi
extra=$(ls "$app/Contents/Frameworks" 2>/dev/null | grep -vx "Sparkle.framework" || true)
[[ -n "$extra" ]] && echo "note: other embedded frameworks (checked above): $(echo $extra | tr '\n' ' ')"

# 3. Sparkle: same signing team as the app, no system profile, https feed.
if [[ -d "$sparkle" ]]; then
  team() { codesign -dv "$1" 2>&1 | sed -n 's/^TeamIdentifier=//p'; }
  app_team=$(team "$app"); sp_team=$(team "$sparkle")
  if [[ "$app_team" != "$sp_team" || "$app_team" == "not set" ]]; then
    echo "FAIL: Sparkle.framework team '$sp_team' ≠ app team '$app_team'"; fail=1
  fi
  profiling=$(/usr/libexec/PlistBuddy -c "Print :SUEnableSystemProfiling" "$info" 2>/dev/null || echo missing)
  if [[ "$profiling" != "false" ]]; then
    echo "FAIL: SUEnableSystemProfiling must be NO (is: $profiling)"; fail=1
  fi
  feed=$(/usr/libexec/PlistBuddy -c "Print :SUFeedURL" "$info" 2>/dev/null || echo "")
  if [[ "$feed" != https://* ]]; then
    echo "FAIL: SUFeedURL must be https (is: '$feed')"; fail=1
  fi
fi

if (( fail )); then exit 1; fi
note=""; [[ -d "$sparkle" ]] && note=" (Sparkle: same team, no system profile, https feed)"
echo "PASS: $count Mach-O file(s) outside Sparkle.framework: URLSession only in the app binary, to $models only (models + t/v1)$note"
