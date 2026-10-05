#!/bin/zsh
# DER (collar 0.25, overlap scored) + change F1 with the bench scorer: zsh score.sh <set> <run dir> [<run dir> …]
# The scorer and manifests are the bench agent's (read only); runs need <id>.rttm + <id>.json.
B=/Users/grshn/Documents/GitHub/Soroka/.claude/worktrees/agent-a25cc8632362222e2/Bench
PY=/Users/grshn/Documents/GitHub/Soroka/Tools/convert/nemotron_diar/.venv/bin/python
set_name=$1; shift
$PY $B/scripts/score_live_diar.py $B/manifests/diar_$set_name.jsonl "$@" 2>&1 | grep -v -i warn
