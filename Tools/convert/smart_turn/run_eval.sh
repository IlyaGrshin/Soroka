#!/bin/zsh
# Smart Turn sweep with soroka-bench perf-dictation (GigaAM fp16_ane, Silero VAD, release 250 ms).
#   zsh run_eval.sh <results root> <speed> "<sets>" "<configs>"
# configs: baseline | t<threshold>[i<incomplete pause>]   e.g. "baseline t0.5 t0.7 t0.9 t0.7i0.7"
# Segmentation decisions are sample-based (VAD and detector are awaited inline), so --speed > 1 gives the same
# cuts/WER; latency (speech end → text) is only meaningful at speed 1.
set -eu
ROOT="${0:A:h}/../../.."
BIG="${SMART_TURN_OUT:-${0:A:h}/out}"
MODELS="${SOROKA_MODELS:-$ROOT/Tools/convert}"
BENCH="$ROOT/Packages/SorokaKit/.build/release/soroka-bench"
OUT="$1"; SPEED="$2"; SETS=(${=3}); CONFIGS=(${=4})
for set in $SETS; do
  for config in $CONFIGS; do
    args=()
    if [[ $config != baseline ]]; then
      t="${config#t}"; t="${t%%i*}"
      args=(--smart-turn "$BIG/smart_turn_v3_2_fp16.aimodel" --turn-threshold "$t")
      [[ $config == *i* ]] && args+=(--incomplete-pause "${config##*i}")
    fi
    echo "== $set $config"
    "$BENCH" perf-dictation --engine gigaam --model "$MODELS/gigaam/out/gigaam_v3_e2e_ctc_fp16_ane.aimodel" --compute ane \
      --vad "$MODELS/silero_vad/out/silero_vad_v6_fp32_explicit.aimodel" --manifest "$ROOT/Bench/manifests/$set.jsonl" \
      --release-delay 250 --warmup 0 --repeat 1 --speed "$SPEED" $args --out "$OUT/$set/$config" \
      | grep -E "speech_end_to_segment|turn_ms|segments_per_item" || true
  done
done
