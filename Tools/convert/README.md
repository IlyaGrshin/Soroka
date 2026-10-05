# Tools/convert

PyTorch → Core AI (`.aimodel`) conversion scripts. One uv project (Python 3.13, pinned
`coreai-torch==0.4.3`, `coreai-core==1.0.0b3`, `coreai-opt==0.3.0`, `torch==2.13.0`);
`coreai-opt` does not support Python 3.14 yet. Downloads and caches go to `.cache/`.

```sh
cd Tools/convert
uv sync
export HF_HOME=$PWD/.cache/hf   # optional; gigaam/common.py defaults to this

# GigaAM-v3 e2e_ctc (Russian ASR with punctuation)
uv run gigaam/export.py                      # all variants -> gigaam/out/
uv run gigaam/export.py --variants fp16      # just one
uv run gigaam/parity.py                      # parity, TTS CER, latency (~6 min)
```

See `gigaam/RESULTS.md` for I/O contracts, the front-end spec, and the measured numbers.
