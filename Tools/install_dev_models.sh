#!/bin/zsh
# Development: expose converted models to the app by symlinking Tools/convert/*/out into
# ~/Library/Application Support/Soroka/models/<name> (no copies; nothing is deleted).
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HOME/Library/Application Support/Soroka/models"
mkdir -p "$DEST"
link() { # name source
  if [[ -e "$DEST/$1" && ! -L "$DEST/$1" ]]; then echo "skip $1: exists and is not a symlink"; return; fi
  ln -sfn "$2" "$DEST/$1" && echo "$1 → $2"
}
link gigaam_v3_e2e_ctc   "$ROOT/Tools/convert/gigaam/out"
link parakeet_ultra      "$ROOT/Tools/convert/parakeet/out/parakeet_ultra"
# Parakeet Unified EN: split assets (stream / offline / step, parakeet/RESULTS_split.md); legacy single asset as fallback
if [[ -d "$ROOT/Tools/convert/parakeet/out/parakeet_unified_en_v2" ]]; then
  link parakeet_unified_en "$ROOT/Tools/convert/parakeet/out/parakeet_unified_en_v2"
else
  link parakeet_unified_en "$ROOT/Tools/convert/parakeet/out/parakeet_unified_en_pal6"   # 6-bit LUT (544 MB), ~25 s load
fi
link silero_vad          "$ROOT/Tools/convert/silero_vad/out"
link pyannote            "$ROOT/Tools/convert/diarization/out/pyannote"
link ls_eend            "$ROOT/Tools/convert/diarization/out/ls_eend"
link gigaam_v3_e2e_rnnt  "$ROOT/Tools/convert/gigaam/out/e2e_rnnt_pal6"   # 6-bit LUT encoder (162 MB), gigaam/RESULTS_palettize.md
link gigaam_v3_e2e_rnnt_fused "$ROOT/Tools/convert/gigaam/out/e2e_rnnt_fused"   # Swift RNN-T decoder weights + piece scores
link smart_turn          "$ROOT/Tools/convert/smart_turn/out"
link nemotron_diar        "$ROOT/Tools/convert/nemotron_diar/out/coreai"   # Nemotron 3 Diarization (live speaker labels)
# AOT: zsh Tools/aot_compile.sh puts <name>.<arch>.aimodelc next to the ANE assets (first load 121 s → ~1 s)
# Parakeet EN offline (dictation EN, post-call EN): the split ANE asset `parakeet_unified_en_offline_pal6.aimodel`
# (static 5/15/30 s buckets, `split.py build offline …`). Only when it has not been built, the legacy single pal6 asset
# (GPU fallback, ~25 s load) stands in as the `_offline_` sibling that ParakeetEngine.Assets.resolve looks for.
offline="$ROOT/Tools/convert/parakeet/out/parakeet_unified_en_v2/parakeet_unified_en_offline_pal6.aimodel"
if [[ -d "$offline" && ! -L "$offline" ]]; then
  echo "parakeet offline: $offline (ANE)"
elif [[ -d "${offline:h}" && -e "$ROOT/Tools/convert/parakeet/out/parakeet_unified_en_pal6/parakeet_unified_en_pal6.aimodel" ]]; then
  ln -sfn ../parakeet_unified_en_pal6/parakeet_unified_en_pal6.aimodel "$offline"
  echo "parakeet offline: legacy pal6 asset (GPU, ~25 s load) — build the ANE one: parakeet/split.py build offline"
fi
