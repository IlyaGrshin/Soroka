#!/bin/zsh
# Live speaker labelling runs: soroka-bench live-diarize on a manifest with one named config.
#   zsh scripts/run_live_diar.sh <ru|ami> <run-name> <labeller args…>
# Models: $DIAR_MODELS (default: the main checkout's Tools/convert/diarization/out), Silero: $SILERO.
set -e
cd "${0:A:h}/.."
set_name=$1; run=$2; shift 2
MODELS=${DIAR_MODELS:-${0:A:h}/../../Tools/convert/diarization/out}
[[ -d $MODELS/ls_eend/ls_eend_ami_step_fp16.aimodel ]] || MODELS=/Users/grshn/Documents/GitHub/Soroka/Tools/convert/diarization/out
SILERO=${SILERO:-/Users/grshn/Documents/GitHub/Soroka/Tools/convert/silero_vad/out/silero_vad_v6_fp32_explicit.aimodel}
BENCH=../Packages/SorokaKit/.build/release/soroka-bench
args=("$@")
args=("${(@)args//@LSEEND@/$MODELS/ls_eend}")
args=("${(@)args//@PYANNOTE@/$MODELS/pyannote}")
args=("${(@)args//@SILERO@/$SILERO}")
$BENCH live-diarize --manifest manifests/diar_$set_name.jsonl --out results/live_diar/$set_name/$run "${args[@]}"
