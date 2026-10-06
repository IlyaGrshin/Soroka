#!/bin/zsh
# Privacy gate for a built Soroka.app: networking is allowed ONLY inside the embedded Sparkle.framework (update checks).
# Fails if
#   - the app binary or any other Mach-O in the bundle references networking APIs (URLSession, Network.framework,
#     sockets…) or links Network/CFNetwork;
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
fail=0

check_macho() {  # $1 = Mach-O file; prints offending symbols / links
  local f=$1 hits linked
  hits=$(nm -u "$f" 2>/dev/null | grep -E "$pattern" || true)
  linked=$(otool -L "$f" 2>/dev/null | tail -n +2 | grep -E "Network\.framework|CFNetwork\.framework" || true)
  if [[ -n "$hits" || -n "$linked" ]]; then
    echo "FAIL: networking references in ${f#$app/}"
    [[ -n "$hits" ]] && echo "$hits" | sed 's/^/    /'
    [[ -n "$linked" ]] && echo "$linked" | sed 's/^/    /'
    return 1
  fi
}

# 1. Every Mach-O outside Sparkle.framework (the app binary, any helper, any other framework or dylib).
count=0
while IFS= read -r -d '' f; do
  [[ "$f" == "$sparkle"/* ]] && continue
  [[ $(file -b "$f") == *Mach-O* ]] || continue
  count=$((count + 1))
  check_macho "$f" || fail=1
done < <(find "$app" -type f -print0)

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
echo "PASS: no networking in $count Mach-O file(s) outside Sparkle.framework$note"
