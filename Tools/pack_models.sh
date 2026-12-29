#!/bin/zsh
# Model packs: build encrypted packs + signed manifest from the dev models, publish them to R2 (bucket soroka-nest,
# served by Tools/cloudflare/nest-worker). Packs are declared in Packages/SorokaKit/Sources/SorokaDelivery/Resources/
# packs.json; the work is done by `soroka-pack` (Packages/SorokaKit/Sources/SorokaPack). Details: Tools/RELEASE.md «Модели».
#
#   zsh Tools/pack_models.sh keys                 create the two keys in the login keychain (once, owner decides)
#   zsh Tools/pack_models.sh files                what goes into each pack (Core ML files, sizes) — no keys needed
#   zsh Tools/pack_models.sh build [opts]         → dist/models/{packs/<version>/…, manifest/latest.json(.sig)}
#        opts: --models DIR (default ~/Library/Application Support/Soroka/models, symlinks followed)
#              --compression none|lzfse (default none: weights don't compress) --part-mib N (default 95, ≤ 95)
#              --previous F (published manifest: its frozen Core AI base entries are copied; default: the last build in dist/models)
#              --force (re-archive unchanged Core ML variants)
#              --catalog F --prefix P (tests: another pack list, object keys under P)
#   zsh Tools/pack_models.sh publish [--dry-run] [--prefix P]   upload missing parts, then the manifest
#   zsh Tools/pack_models.sh verify [--prefix P]  check the built manifest against SOROKA_MANIFEST_PUBLIC_KEY
#
# Keychain items (generic passwords, account "soroka"): soroka-nest-hmac (Worker HMAC, hex — exists already),
# soroka-pack-key (AEA key, hex), soroka-manifest-signing (Ed25519 private key, base64). For tests the environment
# variables SOROKA_PACK_KEY / SOROKA_MANIFEST_SIGNING_KEY / SOROKA_NEST_HMAC override them. Secrets are passed to
# soroka-pack through the environment and never printed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PKG="$ROOT/Packages/SorokaKit"
OUT="${SOROKA_PACKS_OUT:-$ROOT/dist/models}"
BUCKET=soroka-nest
source "$ROOT/Tools/lib.sh"
DOMAIN=$(host_domain)
BASE="https://soroka-nest.$DOMAIN"
cmd=${1:-help}; [[ $# -gt 0 ]] && shift

secret() { security find-generic-password -s "$1" -w 2>/dev/null || true; }
tool() {
  swift build -c release --package-path "$PKG" --product soroka-pack >&2
  "$(swift build -c release --package-path "$PKG" --show-bin-path)/soroka-pack" "$@"
}
opt() {  # name default args… → value of --name in args
  local name=$1 default=$2; shift 2
  while (( $# )); do [[ "$1" == "--$name" && $# -ge 2 ]] && { print -r -- "$2"; return; }; shift; done
  print -r -- "$default"
}

case $cmd in
  keys)
    have_pack=$(secret soroka-pack-key); have_sign=$(secret soroka-manifest-signing)
    if [[ -z "$have_pack" ]]; then
      security add-generic-password -a soroka -s soroka-pack-key -l "Soroka model pack key" -w "$(tool keygen pack)"
      echo "created keychain item soroka-pack-key"
    else
      echo "soroka-pack-key exists (kept)"
    fi
    if [[ -z "$have_sign" ]]; then
      security add-generic-password -a soroka -s soroka-manifest-signing -l "Soroka manifest signing key" -w "$(tool keygen signing)"
      echo "created keychain item soroka-manifest-signing"
    else
      echo "soroka-manifest-signing exists (kept)"
    fi
    unset have_pack have_sign
    public=$(SOROKA_MANIFEST_SIGNING_KEY="$(secret soroka-manifest-signing)" tool public-key)
    echo "manifest public key: $public"
    echo "→ put it into project.yml: SOROKA_MANIFEST_PUBLIC_KEY: \"$public\" and commit (it is public)."
    echo "Back up both items offline (Keychain Access → export): losing the pack key means re-publishing every pack,"
    echo "losing the signing key means shipping a new public key in an app update."
    ;;
  files)
    tool files "$@"
    ;;
  build)
    pack_key=${SOROKA_PACK_KEY:-$(secret soroka-pack-key)}
    signing_key=${SOROKA_MANIFEST_SIGNING_KEY:-$(secret soroka-manifest-signing)}
    if [[ -z "$pack_key" || -z "$signing_key" ]]; then
      echo "FAIL: keys missing in the keychain — run: zsh Tools/pack_models.sh keys" >&2; exit 1
    fi
    args=("$@")
    [[ " ${args[*]} " == *" --models "* ]] || args+=(--models "$HOME/Library/Application Support/Soroka/models")
    SOROKA_PACK_KEY="$pack_key" SOROKA_MANIFEST_SIGNING_KEY="$signing_key" tool build --out "$OUT" "${args[@]}"
    unset pack_key signing_key
    ;;
  publish)
    dry=0; [[ " $* " == *" --dry-run "* ]] && dry=1
    prefix=$(opt prefix "" "$@"); [[ -n "$prefix" && "$prefix" != */ ]] && prefix="$prefix/"
    manifest="$OUT/${prefix}manifest/latest.json"
    [[ -f "$manifest" && -f "$manifest.sig" ]] || { echo "FAIL: $manifest(.sig) missing — build first" >&2; exit 1; }
    hmac=${SOROKA_NEST_HMAC:-$(secret soroka-nest-hmac)}
    [[ -n "$hmac" ]] || { echo "FAIL: keychain item soroka-nest-hmac missing" >&2; exit 1; }
    # Parts already on the host (same size) are skipped: versions are content hashes, so a path never changes meaning.
    missing=$(SOROKA_NEST_HMAC="$hmac" tool missing --base "$BASE" --manifest "$manifest")
    unset hmac
    limit=(); command -v timeout >/dev/null && limit=(timeout 300)  # some connections stall: drop them and retry
    put() {  # key file content-type
      echo "put $BUCKET/$1 ($(du -h "$2" | cut -f1))"
      (( dry )) && return 0
      # Large single PUTs through the Cloudflare API drop now and then («fetch failed»): retry with a pause.
      local attempt
      for attempt in 1 2 3 4 5; do
        $limit npx --yes wrangler@latest r2 object put "$BUCKET/$1" --file "$2" --ct "$3" --remote >/dev/null 2>&1 && return 0
        echo "  attempt $attempt failed, retrying in $((attempt * 5)) s" >&2
        sleep $((attempt * 5))
      done
      echo "FAIL: upload of $1 failed 5 times" >&2
      return 1
    }
    keys=(${(fu)missing})  # unique: a pack without a legacy base lists its parts twice
    for key in $keys; do
      [[ -f "$OUT/$key" ]] || { echo "FAIL: $key is not on the host and not in $OUT (rebuild with --force)" >&2; exit 1; }
    done
    (( dry )) || npx --yes wrangler@latest --version >/dev/null  # fill the npx cache before the parallel runs
    pids=()
    for key in $keys; do  # four parts at a time; any failure stops before the manifest
      while (( ${#jobstates} >= 4 )); do sleep 0.5; done
      put "$key" "$OUT/$key" application/octet-stream & pids+=($!)
    done
    failed=0
    for pid in $pids; do wait $pid || failed=1; done
    (( ! failed )) || { echo "FAIL: manifest not uploaded" >&2; exit 1; }
    if [[ -z "$missing" ]]; then echo "all parts already on the host"; fi
    # The manifest last: clients see a new version only when every part is there.
    put "${prefix}manifest/latest.json" "$manifest" application/json
    put "${prefix}manifest/latest.json.sig" "$manifest.sig" text/plain
    if (( dry )); then echo "(dry run: nothing uploaded)"; fi
    ;;
  verify)
    prefix=$(opt prefix "" "$@"); [[ -n "$prefix" && "$prefix" != */ ]] && prefix="$prefix/"
    public=${SOROKA_MANIFEST_PUBLIC_KEY:-$(sed -n 's/^ *SOROKA_MANIFEST_PUBLIC_KEY: *"\(.*\)"/\1/p' "$ROOT/project.yml" | head -1)}
    [[ -n "$public" ]] || { echo "FAIL: SOROKA_MANIFEST_PUBLIC_KEY is empty in project.yml" >&2; exit 1; }
    tool verify --manifest "$OUT/${prefix}manifest/latest.json" --public-key "$public"
    ;;
  *)
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    ;;
esac
