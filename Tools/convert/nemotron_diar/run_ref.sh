#!/bin/zsh
# NeMo reference runs (CPU): zsh run_ref.sh <config> <set> [<set> …]  → out/ref/<config>/<set>/, logs in out/logs/
# Big outputs and the NeMo environment live in the main checkout, also when this runs from a git worktree.
MAIN=$(git -C "${0:A:h}" rev-parse --path-format=absolute --git-common-dir)
MAIN=${MAIN:h}/Tools/convert/nemotron_diar
cd "${0:A:h}"
PY=$MAIN/.venv/bin/python
LOGS=$MAIN/out/logs
mkdir -p $LOGS
config=$1; shift
for s in "$@"; do
  $PY nemo_ref.py --set $s --config $config > $LOGS/ref_${config}_$s.log 2>&1
  grep -E "RTFx|Error|error" $LOGS/ref_${config}_$s.log | grep -v -i warn
done
