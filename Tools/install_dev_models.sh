#!/bin/zsh
# Development: expose converted models to the app by symlinking Tools/convert/*/out into
# ~/Library/Application Support/Soroka/models/<name> (no copies). Shipping set only (stage-2 cleanup, plan.md
# «Чистка моделей»); links to models the app no longer uses are removed (symlinks only — the converted files stay).
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HOME/Library/Application Support/Soroka/models"
mkdir -p "$DEST"
link() { # name source
  if [[ -e "$DEST/$1" && ! -L "$DEST/$1" ]]; then echo "skip $1: exists and is not a symlink"; return; fi
  ln -sfn "$2" "$DEST/$1" && echo "$1 → $2"
}
for old in gigaam_v3_e2e_ctc parakeet_ultra pyannote ls_eend; do   # bench-only now (SorokaReference)
  if [[ -L "$DEST/$old" ]]; then rm "$DEST/$old" && echo "unlinked $old"; fi
done
# GigaAM: pal6_v2 (linears as 1×1 convs, blocked attention: every bucket really on the ANE), else v1
gigaam="$ROOT/Tools/convert/gigaam/out/e2e_rnnt_pal6_v2"
[[ -d "$gigaam" ]] || gigaam="$ROOT/Tools/convert/gigaam/out/e2e_rnnt_pal6"
link gigaam_v3_e2e_rnnt  "$gigaam"   # 6-bit LUT encoder (~170 MB), gigaam/RESULTS_palettize.md
link gigaam_v3_e2e_rnnt_fused "$ROOT/Tools/convert/gigaam/out/e2e_rnnt_fused"   # Swift RNN-T decoder weights + piece scores
# GigaAM Core ML (macOS 26 path; Tools/convert/gigaam/coreml/export.py): the .mlmodelc siblings of the two .aimodel,
# linked into the same directory (ModelRuntime.asset(for:) looks for <name>.mlmodelc next to <name>.aimodel)
for f in gigaam_v3_e2e_rnnt_fp16_ane gigaam_v3_e2e_rnnt_step_fp16; do
  src="$ROOT/Tools/convert/gigaam/coreml/out/$f.mlmodelc"
  if [[ -d "$src" && ( ! -e "$gigaam/$f.mlmodelc" || -L "$gigaam/$f.mlmodelc" ) ]]; then
    ln -sfn "$src" "$gigaam/$f.mlmodelc" && echo "gigaam_v3_e2e_rnnt/$f.mlmodelc → $src"
  fi
done
# Parakeet Unified EN: v3 = one shared ANE asset (offline buckets + 560 ms streaming window, one weight set) + step;
# v2 = per-use assets (superseded); legacy single asset last (parakeet/RESULTS_split.md)
for d in parakeet_unified_en_v3 parakeet_unified_en_v2 parakeet_unified_en_pal6; do
  if [[ -d "$ROOT/Tools/convert/parakeet/out/$d" ]]; then link parakeet_unified_en "$ROOT/Tools/convert/parakeet/out/$d"; break; fi
done
link nemotron_diar       "$ROOT/Tools/convert/nemotron_diar/out/coreai"   # Nemotron 3 Diarization (live + post-call speakers)
link silero_vad          "$ROOT/Tools/convert/silero_vad/out"
link smart_turn          "$ROOT/Tools/convert/smart_turn/out"
# AOT for the ANE assets above: zsh Tools/aot_compile.sh (first load of a large asset with a cold ANE compiler cache can
# take minutes in ANELargeModelCompilerService — run it once on an idle machine)
