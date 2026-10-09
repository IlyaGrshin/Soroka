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

# model <name> <coreml out dir> <files…> -- <fallback dirs for side files…>
# Each file is taken from the first directory that has it; a missing file leaves the model unlinked.
model() {
  local name=$1 out=$2; shift 2
  local files=() dirs=("$out")
  while (( $# )) && [[ $1 != -- ]]; do files+=("$1"); shift; done
  (( $# )) && shift
  dirs+=("$@")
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
model gigaam_v3_e2e_rnnt "$G/coreml/out" \
  gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc gigaam_v3_e2e_rnnt_step_fp16.mlmodelc frontend.json mel_filters.f32 window.f32 vocab.json \
  -- "$G/out/e2e_rnnt_pal6_v2" "$G/out/e2e_rnnt"
model gigaam_v3_e2e_rnnt_fused "$G/coreml/out/fused" \
  rnnt_step_weights.f16 rnnt_step_weights.json vocab_scores.json -- "$G/out/e2e_rnnt_fused"
P="$CONVERT/parakeet"
model parakeet_unified_en "$P/coreml/out" \
  parakeet_unified_en_ane_pal6.mlmodelc parakeet_unified_en_step_fp16.mlmodelc mel_filters.f32 window.f32 vocab.json \
  -- "$P/out/parakeet_unified_en_v3" "$P/out/parakeet_unified_en"
N="$CONVERT/nemotron_diar"
model nemotron_diar "$N/coreml/out" \
  nemotron_diar_very_low_pal6.mlmodelc mel_filters.f32 window.f32 pre_encode.f32 silence.f32 -- "$N/out/coreai"
model silero_vad "$CONVERT/silero_vad/coreml/out" silero_vad_v6_fp32_explicit.mlmodelc
model smart_turn "$CONVERT/smart_turn/coreml/out" smart_turn_v3_2_fp16.mlmodelc mel_filters.f32 -- "$CONVERT/smart_turn/out"
