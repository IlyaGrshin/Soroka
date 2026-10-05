#!/bin/zsh
# Fails if the app binary references networking APIs (URLSession, Network.framework, sockets).
# usage: Bench/scripts/privacy_audit.sh path/to/Soroka.app
set -euo pipefail
app=${1:?usage: privacy_audit.sh Soroka.app}
bin="$app/Contents/MacOS/$(defaults read "$app/Contents/Info" CFBundleExecutable)"
pattern='URLSession|NSURLConnection|nw_connection|nw_endpoint|NWConnection|NWListener|_socket$|_connect$|_sendto$|CFSocket|CFStreamCreatePairWithSocket|WebSocket'
hits=$(nm -u "$bin" 2>/dev/null | grep -E "$pattern" || true)
linked=$(otool -L "$bin" | grep -E "Network.framework|CFNetwork.framework" || true)
if [[ -n "$hits" || -n "$linked" ]]; then
  echo "FAIL: networking references found in $bin"
  [[ -n "$hits" ]] && echo "$hits"
  [[ -n "$linked" ]] && echo "$linked"
  exit 1
fi
echo "PASS: no networking symbols in $(basename "$bin")"
