#!/bin/zsh
# DER (collar 0.25, overlap scored) + change F1 with the bench scorer: zsh score.sh <set> <run dir> [<run dir> …]
# The scorer and manifests are the bench's (read only); runs need <id>.rttm + <id>.json.
HERE=${0:A:h}
B=$HERE/../../../Bench
PY=$HERE/.venv/bin/python
set_name=$1; shift
$PY $B/scripts/score_live_diar.py $B/manifests/diar_$set_name.jsonl "$@" 2>&1 | grep -v -i warn
