#!/bin/zsh
# DER (collar 0.25, overlap scored) + change F1 with the bench scorer: zsh score.sh <set> <run dir> [<run dir> …]
# The scorer and manifests are the bench agent's (read only); runs need <id>.rttm + <id>.json.
# Big outputs and the NeMo environment live in the main checkout, also when this runs from a git worktree.
MAIN=$(git -C "${0:A:h}" rev-parse --path-format=absolute --git-common-dir)
MAIN=${MAIN:h}/Tools/convert/nemotron_diar
B=${0:A:h}/../../../Bench
PY=$MAIN/.venv/bin/python
set_name=$1; shift
$PY $B/scripts/score_live_diar.py $B/manifests/diar_$set_name.jsonl "$@" 2>&1 | grep -v -i warn
