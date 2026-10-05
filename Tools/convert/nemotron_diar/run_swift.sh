#!/bin/zsh
# Swift engine runs (soroka-bench diarize --engine nemotron) over the bench diarization sets.
#   zsh run_swift.sh <asset file> <ane|cpu> <set> [<set> …]   → out/swift/<asset stem>_<unit>/<set>/
BENCH=${BENCH:-${0:A:h}/../../../Packages/SorokaKit/.build/release/soroka-bench}
M=/Users/grshn/Documents/GitHub/Soroka/.claude/worktrees/agent-a25cc8632362222e2/Bench/manifests
OUTD=/Users/grshn/Documents/GitHub/Soroka/Tools/convert/nemotron_diar/out
asset=$1; unit=$2; shift 2
for s in "$@"; do
  $BENCH diarize --engine nemotron --dir $OUTD/coreai --file $asset --compute $unit --manifest $M/diar_$s.jsonl \
    --out $OUTD/swift/${asset:r}_$unit/$s --dump-probs true 2>&1 | grep -v "^\s*$" | tail -20
done
