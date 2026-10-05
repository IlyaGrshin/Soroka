#!/bin/zsh
# Swift engine runs (soroka-bench diarize --engine nemotron) over the bench diarization sets.
#   zsh run_swift.sh <asset file> <ane|cpu> <set> [<set> …]   → out/swift/<asset stem>_<unit>/<set>/
HERE=${0:A:h}
BENCH=${BENCH:-$HERE/../../../Packages/SorokaKit/.build/release/soroka-bench}
M=$HERE/../../../Bench/manifests
OUTD=${NEMOTRON_DIAR_OUT:-$HERE/out}
asset=$1; unit=$2; shift 2
for s in "$@"; do
  $BENCH diarize --engine nemotron --dir $OUTD/coreai --file $asset --compute $unit --manifest $M/diar_$s.jsonl \
    --out $OUTD/swift/${asset:r}_$unit/$s --dump-probs true 2>&1 | grep -v "^\s*$" | tail -20
done
