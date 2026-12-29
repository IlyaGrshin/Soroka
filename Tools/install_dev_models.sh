#!/bin/zsh
# Development: expose the converted Core ML models to the app without copies. For each model directory of the packs
# layout (packs.json), Tools/convert/.dev_models/<name>/ gets symlinks to the `.mlmodelc` exports
# (Tools/convert/<model>/coreml/out) and the files the engine reads next to them (front-end, vocab, weights), and
# ~/Library/Application Support/Soroka/models/<name> links to that directory. Only Core ML files are exposed (Core AI
# was removed in 0.2.5). Links to models the app no longer uses are removed (symlinks only: the exports stay).
#
# Side files come from the Core ML export directory (`uv run export.py --only aux` in gigaam/parakeet/nemotron_diar
# coreml/, Tools/convert/README.md), else from the model's older export directory that still holds them.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONVERT="$ROOT/Tools/convert"
DEST="$HOME/Library/Application Support/Soroka/models"
STAGE="$CONVERT/.dev_models"
mkdir -p "$DEST" "$STAGE"
link() { # name source
  if [[ -e "$DEST/$1" && ! -L "$DEST/$1" ]]; then echo "skip $1: exists and is not a symlink"; return; fi
  ln -sfn "$2" "$DEST/$1" && echo "$1 → $2"
}
for old in gigaam_v3_e2e_ctc parakeet_ultra pyannote ls_eend; do   # removed models
  if [[ -L "$DEST/$old" ]]; then rm "$DEST/$old" && echo "unlinked $old"; fi
done

# The files of each model directory come from packs.json (paths <name>/<file>; exact names, globs are not expanded
# here); the export directories they are taken from are listed below.
CATALOG="$ROOT/Packages/SorokaKit/Sources/SorokaDelivery/Resources/packs.json"
catalog_files() { # name → its files in packs.json, one per line
  /usr/bin/python3 -c 'import json, sys
for pack in json.load(open(sys.argv[1]))["packs"]:
    for path in pack["files"]:
        directory, _, file = path.partition("/")
        if directory == sys.argv[2]: print(file)' "$CATALOG" "$1"
}
catalog_dirs() { /usr/bin/python3 -c 'import json, sys
print("\n".join(sorted({f.split("/")[0] for p in json.load(open(sys.argv[1]))["packs"] for f in p["files"]})))' "$CATALOG"; }

# model <name> <coreml out dir> [-- <fallback dirs for side files…>]
# Each file is taken from the first directory that has it; a missing file leaves the model unlinked.
handled=()
model() {
  local name=$1 out=$2; shift 2
  (( $# )) && shift
  local dirs=("$out" "$@") files=(${(f)"$(catalog_files "$name")"})
  handled+=("$name")
  if (( ${#files} == 0 )); then echo "skip $name: not in packs.json"; return; fi
  local stage="$STAGE/$name" file dir found
  mkdir -p "$stage"
  find "$stage" -maxdepth 1 -type l -delete
  for file in $files; do
    found=""
    for dir in $dirs; do
      if [[ -e "$dir/$file" ]]; then found="$dir/$file"; break; fi
    done
    if [[ -z "$found" ]]; then
      echo "skip $name: $file not found (export it: Tools/convert/README.md)"
      return
    fi
    ln -sfn "$found" "$stage/$file"
  done
  link "$name" "$stage"
}

G="$CONVERT/gigaam"
model gigaam_v3_e2e_rnnt "$G/coreml/out" -- "$G/out/e2e_rnnt_pal6_v2" "$G/out/e2e_rnnt"
model gigaam_v3_e2e_rnnt_fused "$G/coreml/out/fused" -- "$G/out/e2e_rnnt_fused"
P="$CONVERT/parakeet"
model parakeet_unified_en "$P/coreml/out" -- "$P/out/parakeet_unified_en_v3" "$P/out/parakeet_unified_en"
N="$CONVERT/nemotron_diar"
model nemotron_diar "$N/coreml/out" -- "$N/out/coreai"
model tinyasr "$CONVERT/tinyasr/out"
model silero_vad "$CONVERT/silero_vad/coreml/out"
model smart_turn "$CONVERT/smart_turn/coreml/out" -- "$CONVERT/smart_turn/out"

for name in ${(f)"$(catalog_dirs)"}; do
  (( ${handled[(Ie)$name]} )) || echo "skip $name: in packs.json, but no export directory here (add a model line)"
done
