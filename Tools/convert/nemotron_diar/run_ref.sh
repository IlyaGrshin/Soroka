#!/bin/zsh
# NeMo reference runs (CPU): zsh run_ref.sh <config> <set> [<set> …]  → out/ref/<config>/<set>/, logs in out/logs/
cd "${0:A:h}"
PY=/Users/grshn/Documents/GitHub/Soroka/Tools/convert/nemotron_diar/.venv/bin/python
LOGS=/Users/grshn/Documents/GitHub/Soroka/Tools/convert/nemotron_diar/out/logs
mkdir -p $LOGS
config=$1; shift
for s in "$@"; do
  $PY nemo_ref.py --set $s --config $config > $LOGS/ref_${config}_$s.log 2>&1
  grep -E "RTFx|Error|error" $LOGS/ref_${config}_$s.log | grep -v -i warn
done
