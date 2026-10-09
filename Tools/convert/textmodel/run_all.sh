#!/bin/zsh
# Each eval runs in its own subprocess; failures are logged and skipped (no retries).
cd "$(dirname "$0")"
uv sync -q
PY=.venv/bin/python
run() { local t=${@[-1]}; echo "=== $* $(date +%T)"; "$@" > runs/log_$t.txt 2>&1 && echo "ok $t $(date +%T)" || echo "FAILED $t (see runs/log_$t.txt)"; }
wait_model() { for i in {1..120}; do grep -q "OK $1" dl.log && return 0; grep -q "FAIL $1" dl.log && return 1; sleep 15; done; return 1; }
for spec in "Qwen/Qwen3-1.7B qwen3_1.7b" "Vikhrmodels/QVikhr-3-1.7B-Instruction-noreasoning qvikhr3_1.7b" "Qwen/Qwen3.5-2B qwen3.5_2b"; do
  m=${spec% *}; t=${spec#* }
  if wait_model $m; then
    run $PY cleanup.py $m p1 ${t}_p1
    run $PY cleanup.py $m p2 ${t}_p2
    [[ $m != *3.5* ]] && run $PY summary.py $m $t
  else echo "SKIP $m (download failed)"; fi
done
run $PY cleanup.py rules+sage - rules+sage
echo "ALL DONE $(date +%T)"
