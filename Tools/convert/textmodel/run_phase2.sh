#!/bin/zsh
# Phase 2: rewrite-style prompt (p3) diagnostic, then free disk (only inside textmodel/.hf), then Qwen3-4B summaries.
cd "$(dirname "$0")"
uv sync -q
PY=.venv/bin/python
run() { local t=${@[-1]}; echo "=== $* $(date +%T)"; "$@" > runs/log_$t.txt 2>&1 && echo "ok $t $(date +%T)" || echo "FAILED $t (see runs/log_$t.txt)"; }
run $PY cleanup.py Qwen/Qwen3-1.7B p3 qwen3_1.7b_p3
run $PY cleanup.py Vikhrmodels/QVikhr-3-1.7B-Instruction-noreasoning p3 qvikhr3_1.7b_p3
run $PY cleanup.py Qwen/Qwen3.5-2B p3 qwen3.5_2b_p3
# keep peak disk use of .hf <= ~12.5 GB: drop Qwen3.5-2B and Qwen3-1.7B before fetching Qwen3-4B
rm -rf .hf/hub/models--Qwen--Qwen3.5-2B .hf/hub/models--Qwen--Qwen3-1.7B
echo "=== download Qwen3-4B $(date +%T)"
HF_HOME=$PWD/.hf HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=0 $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-4B', ignore_patterns=['*.bin','*.gguf','*.pt'], max_workers=4)
print('downloaded')" > runs/log_dl4b.txt 2>&1 && echo "ok dl4b $(date +%T)" || echo "FAILED dl4b"
run $PY summary.py Qwen/Qwen3-4B qwen3_4b
echo "PHASE2 DONE $(date +%T)"
