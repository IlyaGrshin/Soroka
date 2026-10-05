#!/bin/zsh
# ANE placement/latency probes on truncated graphs: zsh probe_ane.sh <tag> <export args…>
# Each export / first ANE load runs in its own process (one attempt per config).
cd "${0:A:h}"
PY=/Users/grshn/Documents/GitHub/Soroka/Tools/convert/.venv/bin/python
OUTD=/Users/grshn/Documents/GitHub/Soroka/Tools/convert/nemotron_diar/out/coreai
tag=$1; shift
$PY export.py --tag "_$tag" "$@" 2>&1 | grep -E "^saved|Error" | tail -2
asset=$(ls -d $OUTD/*_$tag.aimodel | tail -1)
$PY placement.py $asset ane 2>&1 | tail -1
$PY parity.py --asset $asset --unit ane --probe 2>&1 | grep step_ms | head -1
