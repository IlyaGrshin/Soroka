#!/bin/zsh
# Duel wave 3: EN live captions — Parakeet Unified buffered streaming at each exported latency.
# usage: zsh Bench/scripts/run_duel_wave3.sh   (from the repo root)
set -u
cd "$(dirname "$0")/../.."
BENCH=Packages/SorokaKit/.build/release/soroka-bench
M=Tools/convert/parakeet/out/parakeet_unified_en/parakeet_unified_en_fp16.aimodel
mkdir -p Bench/results/duel_en_live
# Streaming re-encodes a ~6 s window every 160 ms hop (~0.1 s compute per hop), so full sets would take hours:
# 100-item subsets (created by wave 2), 560 ms on all three, 160 ms on FLEURS only.
for job in "fleurs_en_test_100 560ms" "librispeech_clean_test_500_100 560ms" "librispeech_other_test_500_100 560ms" \
           "fleurs_en_test_100 160ms"; do
  s=${job% *}; lat=${job#* }
  {
    echo "=== unified stream $lat on $s  $(date +%H:%M:%S)"
    dir=$($BENCH asr-stream --model $M --latency $lat --manifest Bench/manifests/$s.jsonl --out Bench/results/duel_en_live 2>&1 \
      | tee /dev/stderr | grep "items →" | sed 's/.*→ //')
    [[ -n "$dir" ]] && (cd Bench && uv run scripts/score.py "$dir" | head -1)
  }
done
echo "done $(date +%H:%M:%S)"
