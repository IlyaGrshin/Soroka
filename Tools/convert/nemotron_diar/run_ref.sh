#!/bin/zsh
# NeMo reference runs (CPU): zsh run_ref.sh <config> <set> [<set> …]  → out/ref/<config>/<set>/, logs in out/logs/
HERE=${0:A:h}
cd "$HERE"
PY=$HERE/.venv/bin/python
LOGS=${NEMOTRON_DIAR_OUT:-$HERE/out}/logs
mkdir -p $LOGS
config=$1; shift
for s in "$@"; do
  $PY nemo_ref.py --set $s --config $config > $LOGS/ref_${config}_$s.log 2>&1
  grep -E "RTFx|Error|error" $LOGS/ref_${config}_$s.log | grep -v -i warn
done
