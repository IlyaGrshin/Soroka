#!/bin/zsh
# Smart Turn sweep with soroka-bench perf-dictation (Silero VAD, release 250 ms).
#   zsh run_eval.sh <results root> <speed> "<sets>" "<configs>"
# configs: baseline | text | t<threshold>[i<incomplete pause>][x<text threshold>]
#   e.g. "baseline t0.5 t0.7 t0.9 t0.7i0.7"; text = text cue alone (incomplete 0.7 s);
#   t0.7i0.7x0.7 = text cue fused with Smart Turn (RESULTS.md «Text cue»)
# Models: the installed Core ML ones from $SOROKA_MODELS (default ~/Library/Application Support/Soroka/models):
# GigaAM e2e_rnnt (the «Text cue» runs; the original sweep used the e2e_ctc Core AI asset, removed in 0.2.5),
# smart_turn/smart_turn_v3_2_fp16.mlmodelc, silero_vad/silero_vad_v6_fp32_explicit.mlmodelc.
# Segmentation decisions are sample-based (VAD, detector and the text cue are awaited inline), so --speed > 1 gives
# the same cuts/WER; latency (speech end → text) is only meaningful at speed 1.
set -eu
ROOT="${0:A:h}/../../.."
MODELS="${SOROKA_MODELS:-$HOME/Library/Application Support/Soroka/models}"
BENCH="$ROOT/Packages/SorokaKit/.build/release/soroka-bench"
OUT="$1"; SPEED="$2"; SETS=(${=3}); CONFIGS=(${=4})
engine=(--engine gigaam-rnnt --model "$MODELS/gigaam_v3_e2e_rnnt" --step-dir "$MODELS/gigaam_v3_e2e_rnnt_fused" --compute ane)
for set in $SETS; do
  for config in $CONFIGS; do
    args=()
    if [[ $config == text ]]; then
      args=(--turn-text 1 --incomplete-pause 0.7)
    elif [[ $config != baseline ]]; then
      t="${config#t}"; t="${t%%[ix]*}"
      args=(--smart-turn "$MODELS/smart_turn/smart_turn_v3_2_fp16.mlmodelc" --turn-threshold "$t")
      if [[ $config == *i* ]]; then i="${config##*i}"; args+=(--incomplete-pause "${i%%x*}"); fi
      [[ $config == *x* ]] && args+=(--turn-text 1 --turn-text-threshold "${config##*x}")
    fi
    echo "== $set $config"
    "$BENCH" perf-dictation $engine \
      --vad "$MODELS/silero_vad/silero_vad_v6_fp32_explicit.mlmodelc" --manifest "$ROOT/Bench/manifests/$set.jsonl" \
      --release-delay 250 --warmup 0 --repeat 1 --speed "$SPEED" $args --out "$OUT/$set/$config" \
      | grep -E "speech_end_to_segment|turn_ms|turn_text_wait|segments_per_item" || true
  done
done
