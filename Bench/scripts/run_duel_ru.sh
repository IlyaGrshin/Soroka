#!/bin/zsh
# RU dictation duel on real speech: every engine/variant × every RU test set; then scoring.
# usage: zsh Bench/scripts/run_duel_ru.sh   (from the repo root; ~20–30 min on M4)
set -u
cd "$(dirname "$0")/../.."
BENCH=Packages/SorokaKit/.build/release/soroka-bench
OUT=Bench/results/duel_ru
mkdir -p $OUT
SETS=(fleurs_ru_test golos_crowd_test_1k golos_farfield_test)
ENGINES=(
  "gigaam Tools/convert/gigaam/out/gigaam_v3_e2e_ctc_fp16_ane.aimodel ane"
  "gigaam Tools/convert/gigaam/out/gigaam_v3_e2e_ctc_int8.aimodel cpu"
  "parakeet Tools/convert/parakeet/out/parakeet_ultra/parakeet_ultra_fp16.aimodel ane"
  "parakeet Tools/convert/parakeet/out/parakeet_ultra/parakeet_ultra_int8.aimodel ane"
  "parakeet Tools/convert/parakeet/out/parakeet_ultra/parakeet_ultra_int4.aimodel ane"
)
for e in $ENGINES; do
  parts=(${=e})
  for s in $SETS; do
    echo "=== ${parts[1]} $(basename ${parts[2]}) ${parts[3]} on $s  $(date +%H:%M:%S)"
    dir=$($BENCH asr --engine ${parts[1]} --model ${parts[2]} --compute ${parts[3]} \
      --manifest Bench/manifests/$s.jsonl --out $OUT 2>&1 | tee /dev/stderr | grep "items →" | sed 's/.*→ //')
    [[ -n "$dir" ]] && (cd Bench && uv run scripts/score.py "$dir" | head -1)
  done
done
echo "done $(date +%H:%M:%S)"
