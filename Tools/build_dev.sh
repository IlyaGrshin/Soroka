#!/bin/zsh
# Debug build of Soroka Dev from the terminal → /Applications/Soroka Dev.app (the scheme's post-action), relaunched.
# DerivedData goes to ./DerivedData.noindex — the same place Xcode uses (workspace setting) — so the only Soroka apps
# on the Mac are /Applications/Soroka.app and /Applications/Soroka Dev.app (Spotlight skips *.noindex).
#
#   zsh Tools/build_dev.sh            build, install, relaunch
#   zsh Tools/build_dev.sh --no-run   build and install only
set -euo pipefail
root=${0:A:h:h}
cd "$root"
xcodegen generate --quiet
mkdir -p DerivedData.noindex
log=DerivedData.noindex/build.log
if ! xcodebuild -project Soroka.xcodeproj -scheme Soroka -configuration Debug -derivedDataPath DerivedData.noindex build \
    >"$log" 2>&1; then
  grep -E "error:" "$log" | sort -u | head -20 >&2
  echo "BUILD FAILED (full log: $log)" >&2
  exit 1
fi
echo "BUILD SUCCEEDED"
if [[ ${1:-} != --no-run ]]; then
  pkill -x "Soroka Dev" || true
  sleep 1
  open "/Applications/Soroka Dev.app"
fi
