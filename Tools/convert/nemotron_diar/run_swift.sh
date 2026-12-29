#!/bin/zsh
# Swift engine runs (soroka-bench diarize --engine nemotron) over the bench diarization sets.
#   zsh run_swift.sh <model file> <ane|cpu> <set> [<set> …]   → out/swift/<model stem>_<unit>/<set>/
# Model directory: $ND_DIR (default coreml/out: nemotron_diar_<config>_pal6.mlmodelc + window, mel_filters, pre_encode,
# silence .f32 from coreml/export.py).
# Big outputs and the NeMo environment live in the main checkout, also when this runs from a git worktree.
MAIN=$(git -C "${0:A:h}" rev-parse --path-format=absolute --git-common-dir)
MAIN=${MAIN:h}/Tools/convert/nemotron_diar
BENCH=${BENCH:-${0:A:h}/../../../Packages/SorokaKit/.build/release/soroka-bench}
M=${0:A:h}/../../../Bench/manifests
ND_DIR=${ND_DIR:-${0:A:h}/coreml/out}
OUTD=$MAIN/out
asset=$1; unit=$2; shift 2
for s in "$@"; do
  $BENCH diarize --engine nemotron --dir $ND_DIR --file $asset --compute $unit --manifest $M/diar_$s.jsonl \
    --out $OUTD/swift/${asset:r}_$unit/$s --dump-probs true 2>&1 | grep -v "^\s*$" | tail -20
done
