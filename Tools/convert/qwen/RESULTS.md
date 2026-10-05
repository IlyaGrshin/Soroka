# Qwen3.5-0.8B (RU+EN vocab-trimmed) → Core AI: status (PAUSED, 2026-10-05)

Machine: M4 (24 GB), macOS 27.0. Stack: `coreai-torch 0.4.3`, `coreai-opt 0.3.0`, `coreai-core 1.0.0b3`, torch 2.13, transformers 5.9.0 (needed for `qwen3_5`).
Source checkpoint: `Qwen/Qwen3.5-0.8B` (post-trained instruct, Apache-2.0), revision `2fc06364715b967f1860aea9cf38778875588b17`. It is 24 layers (18 Gated-DeltaNet linear attention, 6 gated full attention), hidden size 1024, with a tied 248,320-row embedding.

**Status: the work stopped partway at the coordinator's request.** The vocabulary trimming is finished and verified. The PyTorch re-implementation is finished and verified. The Core AI export is **not** finished. The int4 weights fail quality, and the multi-function asset segfaults on the CPU backend. No parity, task or timing numbers were measured on Core AI.

## Prior art reused
- **`apple/coreai-models`** has no Qwen3.5 recipe. It covers qwen2, qwen3 and qwen3_moe only.
- **`john-rocky/coreai-model-zoo`** has `conversion/export_qwen3_5_decode_pipelined.py` and the notes `knowledge/qwen3.5-static-ane.md` and `models/qwen3.5/README.md`. Its graph is decode-only (S=1, loop-free) and depends on its `coreai_models` overlay plus a patched Swift engine. I did not copy that graph and wrote my own (see `common.py`). Two of the zoo's findings carried over:
  - int4 does not survive on this model with either k-means or per-block-linear quantization. int8 per-block-32 is their floor.
  - Per-channel int8 heads are broken on the GPU delegate. Use per-block-32 with absmax symmetric instead.

## 1. Vocabulary trimming: done
Scripts: `corpus.py`, `trim_vocab.py`, `check_vocab.py`.
- **Corpus:** about 137 M characters, 36 M tokens. Downloads total about 160 MB plus rows-API streaming.
  - opus-100 en-ru: 40 M chars EN and 41 M chars RU
  - oasst1 RU/EN: 25 M chars
  - Wikipedia: 14.6 M chars RU and 10.1 M chars EN (rows API)
  - code: 5 M chars
  - Held-out set: every 50th document, 2,453 docs.
- **Kept set: 77,312 of 248,077 tokens** (`--min-count 10`), built from:

  | source of kept tokens | count |
  |---|---|
  | special tokens (26 from `tokenizer.json` + 7 audio/tts tokens declared in `tokenizer_config.json`) | 33 |
  | byte tokens | 256 |
  | rule: pure-Russian Cyrillic tokens | 18,117 |
  | rule: single-character ASCII, Latin-1 and punctuation tokens | 129 |
  | corpus tokens seen at least 10 times | 55,800 |
  | added by merge-ancestry closure | 2,977 |

  The kept set covers 99.63 % of corpus tokens. Because of the closure step, text whose original tokenization uses only kept tokens is tokenized identically. Everything else falls back to shorter pieces or bytes.
- **Files:**
  - `out/vocab_map.json` holds `new_to_orig` (new_id → original id), the special-token ids and the corpus statistics.
  - `out/tokenizer.json` is HF-format with **remapped ids**: vocab, filtered merges and added tokens. Swift can use it directly.
  - Also written: `out/tokenizer_config.json` (remapped) and `out/chat_template.jinja`.
- **Checks on held-out text** (`.cache/results/vocab_check.json`):
  - Exact round trip: **2453/2453 docs**. The chat-template special tokens tokenize identically.
  - Tokenization is identical to the original in 1622/2453 docs. The others split rare words into more pieces. Token-count inflation is +0.15 % (RU wiki/opus), +0.4–1.2 % (EN) and +3.5 % (code).
  - Teacher-forced next-token argmax, full vs trimmed model (fp32): **14773/14795 = 99.85 %**, above the 99.5 % target. The trimmed logits are the full logits restricted to the kept rows, so the argmax can differ only where the full model's argmax is a dropped token.

## 2. PyTorch re-implementation for export: done and verified (`common.py`)
`QwenStep` takes a static number of tokens N per function. All caches are explicit: `k_cache`/`v_cache` f16 [6,2,4096,256], `conv_state` [18,6144,3] and `rec_state` [18,16,128,128]. The host writes the new K/V rows. Padded prefill tokens use position_id = -1 and leave the GDN state unchanged (beta = 0, g = 0, and the conv state is taken from the last valid inputs). The tied embedding gathers from the head table.
- The decode path matches HF transformers to within 9e-5 in logits (fp32).
- The chunked prefill (chunk 64) and the unrolled verify path match token-by-token decode to within 7e-5. This holds with padding (`tests/check_reimpl.py`, scratch checks).
- **Bug found and fixed:** the Neumann-product triangular inverse is numerically unstable on real activations: huge alternating powers cancel, giving a logit error of 6.6. I replaced it with a block-recursive unit-lower-triangular inverse (`unit_lower_inverse`). It has no matmul with K=1.
- An fp16-cast exported program run in PyTorch gives 30/30 argmax agreement and cos ≥ 0.99996.

## 3. Quantization quality (PyTorch, `tests/quant_sens.py`)
Fake quantization, round-to-nearest. Measured as teacher-forced argmax agreement and KL against the fp32 trimmed model, over 6×256 held-out RU/EN tokens:

| config | argmax agree | KL |
|---|---|---|
| int8 b32 everything (incl. head) | 98.1 % | 0.0006 |
| fp transformer, int8 b32 head | 99.2 % | 0.0001 |
| **int4 b32 (RTN)** | **73.4 %** | 0.195 |
| int4 b16 | 76.4 % | 0.138 |
| int4, with one group in int8 (GDN qkv / z / out, attn, MLP gate+up, MLP down, layers 0–1, layers 22–23) | 73–77 % | 0.13–0.19 |

**int4 RTN fails, and no single layer group is the culprit**, which matches the zoo's finding. The real coreai-opt int4 quantizer gives 19/30 argmax agreement in PyTorch.

`gptq.py` (sequential GPTQ, block-32 grid identical to coreai-opt's) is written but was **stopped after 2 of 24 layers** because of the time budget. It is the next thing to try for int4. As written it would take about 40 min on CPU; caching hidden states between layers would make it about 3 min. If int4 stays poor, the fallback is **int8 per-block-32 everywhere**, at about 0.6 GB.

## 4. Core AI findings (all CPU, `SpecializationOptions.cpu_only()`)
1. **`x * rsqrt(sum(x*x, -1) + eps)` is miscomputed: the result is about sqrt(D) = 11.2× too large.** It looks like the expression is fused as an RMS norm, using a mean instead of a sum. This is the GDN q/k L2 norm with D = 128.
   - Effect: in the first `_dbg` int4 asset (decode only), the rec state came out 11.2× too large, giving NaN after 3 steps and 1/30 argmax agreement.
   - Fix: write it as `x / sqrt(sum(x*x) + eps)`. After the fix, a 4-layer fp16 decode asset matches PyTorch to fp16 noise: logits Δ ≤ 0.27 out of about 12, rec state Δ ≤ 0.02, 12 steps.
   - `tests/debug_layers.py` reproduces it.
2. **SIGSEGV (exit 139) in libBNNS at 03:46:54, CPU backend.** The asset is `.cache/dbgfns_l4.aimodel`: fp16 weights, 4 layers (3 GDN + 1 attention), trimmed vocab, built by `tests/debug_fns.py export 4`.
   - **Contents:** four entrypoints, `decode` (N=1), `verify` (N=8), `prefill_64` and `prefill_256`, all with static shapes.
   - **Inputs:**
     - `input_ids` int32 [1,N]
     - `position_ids` int32 [1,N]
     - `k_cache`/`v_cache` f16 [1,2,4096,256]
     - `conv_state` f16 [3,6144,3]
     - `rec_state` f16 [3,16,128,128]
   - **Outputs:**
     - `logits` f16 [1,N or 1,77312]
     - `new_k`/`new_v` [1,2,N,256]
     - `new_conv_state`
     - `new_rec_state`
   - **Crash point:** the process dies inside `await AIModel.load(path, specialization_options=cpu_only())` (rt.py `Model.load`), before any function runs. "loaded" was never printed.
   - **Reproduction count:** the crash first happened with all 4 functions loaded. It then reproduced once each when loading only `decode`, only `verify` and only `prefill_64` (`load_function` of a single entrypoint). That makes 4 crashes in total, all from this asset.
   - **Comparison:** single-entrypoint assets of the same model loaded and ran fine: the 24-layer int4 decode asset and the 4-layer fp16 decode asset. This matches the Whisper agent's report that a multi-function asset crashes at load.
   - **Not established:** whether the multi-function container itself is the cause, or something specific to the `verify`/`prefill` graphs (unrolled GDN, chunked GDN with block-triangular inverse, conv_sel matmul [6144, N+3]×[N+3, 3]). The next step is a single-function `prefill_64` asset, run once in a subprocess.
3. **Weights are deduplicated** across entrypoints in one asset (a 3-entrypoint test asset is the same size as a 1-entrypoint one). That makes one asset with several static-N functions the right layout, if the load crash can be avoided.

`export.py` was switched to write one asset per function (`<stem>_<variant>_<fn>.aimodel`, default int8, `decode` + `prefill_64`), but it was never run in that form.

## Not done
- **Not started:**
  - Core AI parity (argmax agreement and greedy equality on 10 prompts)
  - the dictation-cleanup task check
  - the summary test
  - all timings
  - speculative and n-gram decoding
  - the GPU attempt (skipped as instructed)
  - `model.json`
  - `parity.py`
- **No GPU or ANE run** was made in this folder.

## Next steps (when resumed)
1. **Test the crash cause:** build a single-function `prefill_64` fp16 asset of the 4-layer debug model and run it once, crash-isolated. If it loads, ship one asset per function (weights duplicated per function) or find what kills the multi-function load.
2. **Fix int4 quality:** finish GPTQ with cached hidden states and judge it with `quant_sens`-style agreement. If agreement is below about 97 %, ship int8 per-block-32 (head int8 b32 symmetric).
3. **Build `parity.py`:** teacher-forced argmax agreement and 10-prompt greedy equality against `QwenStep` fp32, then the 20-sentence edit-list cleanup task and CPU timings. After that, one GPU attempt.

## Files
- **Code:**
  - `common.py` (model and helpers)
  - `corpus.py`
  - `trim_vocab.py`
  - `check_vocab.py`
  - `export.py`
  - `gptq.py`
  - `rt.py` (runtime wrapper)
  - `tests/check_reimpl.py`
  - `tests/quant_sens.py`
  - `tests/debug_layers.py`
  - `tests/debug_fns.py`
- **Outputs:**
  - `out/vocab_map.json`
  - `out/tokenizer.json`
  - `out/tokenizer_config.json`
  - `out/chat_template.jinja`
- **Leftovers (not deleted; `rm` refused):**
  - `out/qwen3_5_0_8b_ruen_int4_dbg.aimodel` (350 MB). Broken: it predates the L2-norm fix and its int4 RTN quality is bad.
  - `.cache/dbg_l4_fp16.aimodel` (debug asset, works)
  - `.cache/dbgfns_l4.aimodel` (the crashing asset)
  - `.cache/dbg*_ref.npy`
  - `.cache/corpus/` (`opus_enru.parquet` 124 MB, `oasst.jsonl.gz` 34 MB, `train.jsonl` 184 MB, `heldout.jsonl`, `dl.sh`, `dl.log`, an empty `fw2_ru.parquet.part`)
  - `.cache/zoo` and `.cache/apple` (shallow clones of the reference repos, 86 MB)
  - `.cache/hf` (Qwen3.5-0.8B checkpoint)
  - `.cache/gptq.log`
- **Core AI specialization caches** created by this folder's runs live in `~/Library/Caches/coreai-cache`. They come from 4 asset specializations, all CPU.
