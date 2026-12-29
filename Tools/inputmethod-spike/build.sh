#!/bin/zsh
# Builds the input method prototype and its tools into $1 (default: ./build). Installing is manual (README.md).
set -euo pipefail
cd "${0:A:h}"
OUT=${1:-build}
ID=${CODESIGN_IDENTITY:-Apple Development}  # a name or SHA-1 from `security find-identity -v -p codesigning`
APP="$OUT/SorokaSpike.app/Contents"
mkdir -p "$APP/MacOS" "$APP/Resources"
cp Info.plist "$APP/Info.plist"
sips -s format tiff -z 32 32 "/Applications/Soroka Dev.app/Contents/Resources/AppIcon.icns" --out "$APP/Resources/icon.tiff" >/dev/null
swiftc -swift-version 5 -O -target arm64-apple-macos15.0 ime.swift -o "$APP/MacOS/SorokaSpike"
for tool in driver imswitch timing; do
  swiftc -swift-version 5 -O -target arm64-apple-macos15.0 $tool.swift -o "$OUT/$tool"
done
codesign --force -s "$ID" "$OUT/SorokaSpike.app" "$OUT/driver" "$OUT/imswitch" "$OUT/timing"
echo "built into $OUT"
