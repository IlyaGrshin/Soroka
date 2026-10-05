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
# Parakeet EN split assets have no ANE offline buckets: offline (dictation EN, post-call EN) uses the legacy single
# pal6 asset as the `_offline_` sibling that ParakeetEngine.Assets.resolve looks for.
if [[ -e "$ROOT/Tools/convert/parakeet/out/parakeet_unified_en_pal6/parakeet_unified_en_pal6.aimodel" ]]; then
  ln -sfn ../parakeet_unified_en_pal6/parakeet_unified_en_pal6.aimodel \
    "$ROOT/Tools/convert/parakeet/out/parakeet_unified_en_v2/parakeet_unified_en_offline_pal6.aimodel"
fi
