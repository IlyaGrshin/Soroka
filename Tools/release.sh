#!/bin/zsh
# Builds a signed, notarized, stapled Soroka DMG (+ Sparkle appcast entry when the Sparkle key exists) into dist/.
# Nothing is uploaded: Tools/publish.sh does that. See Tools/RELEASE.md.
#
# usage: Tools/release.sh <version> [--beta] [--skip-notarize]
#   <version>        CFBundleShortVersionString, e.g. 0.2.0. CFBundleVersion (the number Sparkle compares) goes up
#                    by one whenever <version> changes; re-running the same version keeps it.
#   --beta           the appcast item goes to Sparkle channel "beta" (only users with «Бета-версии» get it)
#   --skip-notarize  local test build: no Apple notary submission, no stapling (Gatekeeper will reject it)
set -euo pipefail

usage() { sed -n '5,10p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
version="" beta=0 notarize=1
for arg in "$@"; do
  case $arg in
    --beta) beta=1 ;;
    --skip-notarize) notarize=0 ;;
    -h|--help) usage ;;
    -*) echo "unknown option: $arg"; usage ;;
    *) [[ -z $version ]] && version=$arg || usage ;;
  esac
done
[[ $version =~ '^[0-9]+\.[0-9]+(\.[0-9]+)?([-.][0-9A-Za-z.]+)?$' ]] || { echo "bad or missing version: '$version'"; usage; }

root=${0:A:h:h}
cd "$root"
IDENTITY="Developer ID Application: Ilya Grishin (S4E25ZD72L)"
TEAM=S4E25ZD72L
NOTARY_PROFILE=soroka-notary
VOLUME=Soroka
dist=$root/dist
build=$dist/build.noindex  # .noindex: Spotlight skips it, so intermediate Soroka.app copies don't show up in search
updates=$dist/updates           # every released DMG + appcast.xml (generate_appcast reads and extends it)
dmg=$dist/Soroka-$version.dmg
log=$dist/release-$version.log
mkdir -p "$build" "$updates"
: > "$log"

step() { print -P "%F{cyan}==>%f $*"; print "==> $*" >> "$log"; }
die() { print -P "%F{red}error:%f $*" >&2; exit 1; }
run() { "$@" >> "$log" 2>&1 || { tail -40 "$log" >&2; die "failed: $1 (full log: $log)"; }; }

for tool in xcodegen xcodebuild hdiutil codesign xcrun python3; do
  command -v $tool >/dev/null || die "$tool not found"
done
[[ $(security find-identity -v -p codesigning) == *"$IDENTITY"* ]] || die "signing identity not in keychain: $IDENTITY"
if (( notarize )); then
  xcrun notarytool history --keychain-profile "$NOTARY_PROFILE" >/dev/null 2>&1 \
    || die "notarytool profile '$NOTARY_PROFILE' not usable (xcrun notarytool store-credentials $NOTARY_PROFILE …)"
fi
[[ -d /Volumes/$VOLUME ]] && die "/Volumes/$VOLUME is mounted — eject it first (the DMG layout addresses the disk by name)"

# 1. Version ---------------------------------------------------------------------------------------------------------
current=$(sed -n 's/^ *CFBundleShortVersionString: "\(.*\)"$/\1/p' project.yml)
build_number=$(sed -n 's/^ *CFBundleVersion: "\(.*\)"$/\1/p' project.yml)
[[ -n $current && $build_number == <-> ]] || die "cannot read CFBundleShortVersionString/CFBundleVersion from project.yml"
bumped=0
if [[ $current != "$version" ]]; then
  bumped=1
  build_number=$((build_number + 1))
  sed -i '' -e "s/^\( *CFBundleShortVersionString: \)\".*\"$/\1\"$version\"/" \
            -e "s/^\( *CFBundleVersion: \)\".*\"$/\1\"$build_number\"/" project.yml
fi
step "Soroka $version ($build_number)$( ((beta)) && echo ' [beta]')"

# 2. Sparkle key (public half only; the private key never leaves the keychain) ----------------------------------------
sparkle_bin=""
sparkle_key=$(sed -n 's/^ *SPARKLE_PUBLIC_ED_KEY: *"\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' project.yml)
key_in_keychain=0
security find-generic-password -s "https://sparkle-project.org" -a ed25519 >/dev/null 2>&1 && key_in_keychain=1

# Model downloads: the build phase (Tools/gen_nest_secrets.sh) embeds soroka-nest-hmac + soroka-pack-key from the
# keychain; the manifest public key comes from project.yml. Without them the app says downloads are not configured.
manifest_key=$(sed -n 's/^ *SOROKA_MANIFEST_PUBLIC_KEY: *"\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' project.yml)
for item in soroka-nest-hmac soroka-pack-key; do
  security find-generic-password -s $item >/dev/null 2>&1 \
    || print -P "%F{yellow}warning:%f keychain item $item missing — model downloads will be off (zsh Tools/pack_models.sh keys)"
done
[[ -n $manifest_key ]] || print -P "%F{yellow}warning:%f SOROKA_MANIFEST_PUBLIC_KEY empty in project.yml — model downloads will be off"

# 3. Archive + export ------------------------------------------------------------------------------------------------
step "xcodegen"
run xcodegen generate
step "resolve packages"
run xcodebuild -resolvePackageDependencies -project Soroka.xcodeproj -scheme Soroka \
  -clonedSourcePackagesDirPath "$build/SourcePackages"
sparkle_bin=$build/SourcePackages/artifacts/sparkle/Sparkle/bin
if [[ -z $sparkle_key && $key_in_keychain == 1 ]]; then
  sparkle_key=$("$sparkle_bin/generate_keys" -p 2>/dev/null | tail -1) || sparkle_key=""
  [[ -n $sparkle_key ]] && print -P "%F{yellow}note:%f using the Sparkle public key from the keychain; put it into SPARKLE_PUBLIC_ED_KEY in project.yml"
fi
[[ -z $sparkle_key ]] && print -P "%F{yellow}note:%f no Sparkle key — this build has updates disabled and no appcast entry is made"

step "archive (Release)"
rm -rf "$build/Soroka.xcarchive" "$build/export"
run xcodebuild archive -project Soroka.xcodeproj -scheme Soroka -configuration Release \
  -destination 'generic/platform=macOS' \
  -archivePath "$build/Soroka.xcarchive" \
  -clonedSourcePackagesDirPath "$build/SourcePackages" \
  -derivedDataPath "$build/DerivedData" \
  ARCHS=arm64 \
  ${sparkle_key:+SPARKLE_PUBLIC_ED_KEY=$sparkle_key}
step "export (Developer ID)"
run xcodebuild -exportArchive -archivePath "$build/Soroka.xcarchive" -exportPath "$build/export" \
  -exportOptionsPlist Tools/ExportOptions.plist
app=$build/export/Soroka.app
[[ -d $app ]] || die "export produced no Soroka.app"

# 4. Verify ----------------------------------------------------------------------------------------------------------
step "verify signature"
run codesign --verify --deep --strict --verbose=2 "$app"
sig=$(codesign -dvv "$app" 2>&1)
[[ $sig == *"Authority=$IDENTITY"* ]] || die "app is not signed with $IDENTITY"
[[ $sig == *"Timestamp="* ]] || die "no secure timestamp"
[[ $sig == *flags=*runtime* ]] || die "hardened runtime is off"
[[ $(/usr/libexec/PlistBuddy -c "Print :CFBundleIdentifier" "$app/Contents/Info.plist") == com.grshn.soroka ]] \
  || die "unexpected bundle identifier"
[[ $(/usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" "$app/Contents/Info.plist") == "$version" ]] \
  || die "version mismatch in the built app"
step "privacy audit"
zsh Bench/scripts/privacy_audit.sh "$app" | tee -a "$log"
step "size budget"
python3 Bench/scripts/check_budget.py --app "$app" --packs /nonexistent --debug-dir /nonexistent | tee -a "$log"

notary_submit() {  # $1 = file; fails unless Accepted
  local out id state
  out=$(xcrun notarytool submit "$1" --keychain-profile "$NOTARY_PROFILE" --wait --output-format json 2>>"$log") || true
  print -r -- "$out" >> "$log"
  id=$(print -r -- "$out" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("id",""))' 2>/dev/null || true)
  state=$(print -r -- "$out" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("status",""))' 2>/dev/null || true)
  print "   notarization ${id:-?}: ${state:-no answer}"
  if [[ -n $id ]]; then
    xcrun notarytool log "$id" --keychain-profile "$NOTARY_PROFILE" "$dist/notary-$version-${1:t:r}.json" >/dev/null 2>&1 || true
  fi
  [[ $state == Accepted ]] || die "notarization of ${1:t} failed — see $dist/notary-$version-${1:t:r}.json"
}

# 5. Notarize + staple the app (so the copy inside the DMG works offline on first launch) --------------------------
if (( notarize )); then
  step "notarize app"
  rm -f "$build/Soroka.zip"
  run ditto -c -k --keepParent "$app" "$build/Soroka.zip"
  notary_submit "$build/Soroka.zip"
  run xcrun stapler staple "$app"
  step "Gatekeeper (app)"
  spctl -a -vv "$app" 2>&1 | tee -a "$log"
fi

# 6. DMG -------------------------------------------------------------------------------------------------------------
step "DMG"
stage=$build/dmg
rm -rf "$stage" "$build/rw.dmg" "$dmg"
mkdir -p "$stage/.background"
run ditto "$app" "$stage/Soroka.app"
ln -s /Applications "$stage/Applications"
[[ -f Tools/dmg/background.png ]] || swift Tools/dmg/make_background.swift Tools/dmg/ >> "$log" 2>&1
run tiffutil -cathidpicheck Tools/dmg/background.png Tools/dmg/background@2x.png -out "$stage/.background/background.tiff"
size_mb=$(( $(du -sm "$stage" | cut -f1) + 20 ))
run hdiutil create -volname "$VOLUME" -srcfolder "$stage" -fs APFS -format UDRW -size ${size_mb}m "$build/rw.dmg"
mount_dir=$(hdiutil attach -readwrite -noverify -noautoopen "$build/rw.dmg" 2>>"$log" | sed -n 's|.*\(/Volumes/.*\)$|\1|p' | tail -1)
[[ $mount_dir == /Volumes/$VOLUME ]] || { [[ -n $mount_dir ]] && hdiutil detach "$mount_dir" -quiet; die "DMG mounted at '$mount_dir'"; }
if osascript Tools/dmg/layout.applescript "$VOLUME" >> "$log" 2>&1; then
  for _ in {1..20}; do [[ -f $mount_dir/.DS_Store ]] && break; sleep 0.5; done
  [[ -f $mount_dir/.DS_Store ]] && cp "$mount_dir/.DS_Store" Tools/dmg/DS_Store   # template for runs without Finder
elif [[ -f Tools/dmg/DS_Store ]]; then
  print -P "%F{yellow}note:%f Finder layout failed (Automation permission?) — using Tools/dmg/DS_Store"
  cp Tools/dmg/DS_Store "$mount_dir/.DS_Store"
else
  print -P "%F{yellow}note:%f Finder layout failed and no template — DMG window uses Finder defaults"
fi
rm -rf "$mount_dir/.fseventsd" "$mount_dir/.Trashes" 2>/dev/null || true
sync
for attempt in {1..5}; do hdiutil detach "$mount_dir" -quiet && break; sleep 2; done
[[ -d $mount_dir ]] && hdiutil detach "$mount_dir" -force -quiet
run hdiutil convert "$build/rw.dmg" -format ULFO -o "$dmg"
rm -f "$build/rw.dmg"
step "sign DMG"
run codesign --sign "$IDENTITY" --timestamp "$dmg"
run codesign --verify --verbose=2 "$dmg"

# 7. Notarize + staple the DMG ---------------------------------------------------------------------------------------
if (( notarize )); then
  step "notarize DMG"
  notary_submit "$dmg"
  run xcrun stapler staple "$dmg"
  run xcrun stapler validate "$dmg"
  step "Gatekeeper (DMG)"
  spctl -a -t open --context context:primary-signature -vv "$dmg" 2>&1 | tee -a "$log"
fi
dmg_bytes=$(stat -f %z "$dmg")
(( dmg_bytes <= 40 * 1024 * 1024 )) || die "DMG is $((dmg_bytes / 1024 / 1024)) MB > 40 MB budget"

# 8. Appcast (needs the Sparkle private key in the keychain; generate_appcast signs the DMG with it) ----------------
if [[ -n $sparkle_key && $key_in_keychain == 1 ]]; then
  domain=$(sed -n 's/^ *SOROKA_HOST_DOMAIN: *\(.*\)$/\1/p' project.yml)
  step "appcast (https://soroka-tail.$domain/)"
  # The appcast keeps earlier items; start from the published one when this machine has no local copy.
  if [[ ! -f $updates/appcast.xml ]]; then
    curl -fsS --max-time 15 "https://soroka-tail.$domain/appcast.xml" -o "$updates/appcast.xml" 2>>"$log" \
      || rm -f "$updates/appcast.xml"
  fi
  cp "$dmg" "$updates/"
  channel_args=()
  (( beta )) && channel_args=(--channel beta)
  run "$sparkle_bin/generate_appcast" --download-url-prefix "https://soroka-tail.$domain/" \
    --maximum-deltas 0 "${channel_args[@]}" -o "$updates/appcast.xml" "$updates"
  # Sparkle offers an item only to Macs with at least its sparkle:minimumSystemVersion, which generate_appcast copies
  # from the app's LSMinimumSystemVersion (= the deployment target: 15.0 since 0.2.3, 26.0 in 0.2.1–0.2.2, 27.0 in 0.2.0).
  min_os=$(/usr/libexec/PlistBuddy -c "Print :LSMinimumSystemVersion" "$app/Contents/Info.plist")
  /usr/bin/python3 - "$updates/appcast.xml" "Soroka-$version.dmg" "$min_os" <<'EOF' || die "appcast item for $version has no sparkle:minimumSystemVersion $min_os"
import sys, xml.etree.ElementTree as ET
ns = {"sparkle": "http://www.andymatuschak.org/xml-namespaces/sparkle"}
for item in ET.parse(sys.argv[1]).getroot().iter("item"):
    enclosure = item.find("enclosure")
    if enclosure is not None and enclosure.get("url", "").endswith(sys.argv[2]):
        found = item.findtext("sparkle:minimumSystemVersion", namespaces=ns)
        sys.exit(0 if found == sys.argv[3] else 1)
sys.exit(1)
EOF
else
  print -P "%F{yellow}note:%f skipped appcast (no Sparkle key — see Tools/RELEASE.md, «Ключи Sparkle»)"
fi

# Only the DMG stays: no intermediate Soroka.app copies (archive, export, DMG staging, DerivedData) are kept, so the
# Mac has exactly /Applications/Soroka.app and /Applications/Soroka Dev.app. dSYMs are kept for crash symbolication;
# SourcePackages (Sparkle tools, no app) is kept so the next release resolves faster.
step "clean up"
symbols=$dist/symbols/$version
rm -rf "$symbols"; mkdir -p "$symbols"
[[ -d $build/Soroka.xcarchive/dSYMs ]] && ditto "$build/Soroka.xcarchive/dSYMs" "$symbols"
rm -rf "$build/Soroka.xcarchive" "$build/export" "$build/dmg" "$build/DerivedData"

step "done"
print "   DMG:   $dmg ($(( (dmg_bytes + 524288) / 1048576 )) MB)"
print "   dSYMs: $symbols"
(( notarize )) || print -P "   %F{yellow}not notarized%f (--skip-notarize)"
[[ -f $updates/appcast.xml ]] && print "   feed:  $updates/appcast.xml → Tools/publish.sh $version"
print "   log:   $log"
(( bumped )) && print "   project.yml: version $current → $version ($build_number) — commit it."
exit 0
