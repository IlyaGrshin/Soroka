#!/bin/zsh
# Duel wave 2 (after the RU duel): EN dictation/live engines on EN sets, and Whisper references on RU/EN subsets.
# usage: zsh Bench/scripts/run_duel_wave2.sh   (from the repo root)
set -u
cd "$(dirname "$0")/../.."
BENCH=Packages/SorokaKit/.build/release/soroka-bench
P=Tools/convert/parakeet/out
W=Tools/convert/whisper/out

run() { # out_dir manifest engine args...
  local out=$1 manifest=$2; shift 2
  echo "=== $* on $manifest  $(date +%H:%M:%S)"
  local dir=$($BENCH asr "$@" --manifest Bench/manifests/$manifest.jsonl --out $out 2>&1 | tee /dev/stderr | grep "items →" | sed 's/.*→ //')
  [[ -n "$dir" ]] && (cd Bench && uv run scripts/score.py "$dir" | head -1)
}

mkdir -p Bench/results/duel_en Bench/results/duel_ru_whisper
for s in fleurs_en_test librispeech_clean_test_500 librispeech_other_test_500; do
  run Bench/results/duel_en $s --engine apple --lang en
  run Bench/results/duel_en $s --engine parakeet --model $P/parakeet_unified_en/parakeet_unified_en_fp16.aimodel --compute ane
  run Bench/results/duel_en $s --engine parakeet --model $P/parakeet_unified_en/parakeet_unified_en_int8.aimodel --compute ane
  run Bench/results/duel_en $s --engine parakeet --model $P/parakeet_ultra/parakeet_ultra_fp16.aimodel --compute ane
done
# Whisper (CPU, ~4–5 s/utterance): 100-item subsets; the other engines are rescored on the same subsets.
python3 - <<'EOF'
import json, random
for name in ["fleurs_en_test", "librispeech_clean_test_500", "librispeech_other_test_500"]:
    rows = [l for l in open(f"Bench/manifests/{name}.jsonl") if l.strip()]
    open(f"Bench/manifests/{name}_100.jsonl", "w").write("".join(random.Random(0).sample(rows, 100)))
EOF
for s in fleurs_ru_test_100 golos_crowd_test_1k_100 golos_farfield_test_100; do
  run Bench/results/duel_ru_whisper $s --engine whisper --model $W/whisper_large_v3_turbo_int4_encoder.aimodel
  run Bench/results/duel_ru_whisper $s --engine whisper --model $W/whisper_large_v3_turbo_ru_int4_encoder.aimodel
  run Bench/results/duel_ru_whisper $s --engine gigaam --model Tools/convert/gigaam/out/gigaam_v3_e2e_ctc_fp16_ane.aimodel --compute ane
  run Bench/results/duel_ru_whisper $s --engine parakeet --model $P/parakeet_ultra/parakeet_ultra_fp16.aimodel --compute ane
done
for s in fleurs_en_test_100 librispeech_clean_test_500_100 librispeech_other_test_500_100; do
  run Bench/results/duel_en_whisper $s --engine whisper --model $W/whisper_large_v3_turbo_int4_encoder.aimodel
  run Bench/results/duel_en_whisper $s --engine apple --lang en
  run Bench/results/duel_en_whisper $s --engine parakeet --model $P/parakeet_unified_en/parakeet_unified_en_fp16.aimodel --compute ane
done
echo "done $(date +%H:%M:%S)"
