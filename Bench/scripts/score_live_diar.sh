#!/bin/zsh
# zsh scripts/score_live_diar.sh <set> <run> [<run> …] [-v]  → scripts/score_live_diar.py on results/live_diar/<set>/<run>
cd "${0:A:h}/.."
set_name=$1; shift
runs=()
for r in "$@"; do
  if [[ $r == -v ]]; then runs+=(-v); else runs+=(results/live_diar/$set_name/$r); fi
done
uv run -q --with pyannote.metrics scripts/score_live_diar.py manifests/diar_$set_name.jsonl "${runs[@]}" 2>&1 | grep -v -e "UserWarning" -e "warnings.warn("
