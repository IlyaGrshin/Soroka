# Qwen3.5-0.8B (RU+EN trimmed vocab) → Core AI

> **0.2.5:** the Core AI runtime and this directory's exporter (`.aimodel`, coreai-torch / coreai-opt) were removed; only this record of the measurements remains. Everything below is historical.

Run on 2026-10-05: M4 (24 GB), macOS 27.0, `coreai-torch 0.4.3`, `coreai-opt 0.3.0`, `coreai-core 1.0.0b3`, torch 2.13, transformers 5.9.0 (the first version with `qwen3_5`).

Source: `Qwen/Qwen3.5-0.8B` (instruct, Apache-2.0), revision `2fc06364715b967f1860aea9cf38778875588b17`. It has 24 layers: 18 Gated-DeltaNet (GDN) linear-attention layers and 6 gated full-attention layers. Hidden size is 1024, and the 248,320-row embedding is tied to the output head. Only the text decoder is converted.

Another agent's GigaAM conversion was running on the machine at the same time, so treat the timings as indicative.

```sh
uv sync
uv run corpus.py && uv run trim_vocab.py && uv run check_vocab.py   # vocabulary trimming + checks
uv run export.py --variant int8                                      # out/qwen3_5_0_8b_ruen_int8.aimodel
uv run model_json.py                                                 # out/model.json
uv run parity.py --variant int8 --units cpu      # then, once: --units gpu
uv run python tests/time_calls.py cpu|gpu        # call-only timings (no host copies)
uv run gptq.py                                   # int4 GPTQ study (not shipped)
```

## Starting point
- **Official recipes:** `apple/coreai-models` covers qwen2, qwen3 and qwen3_moe, but not Qwen3.5.
- **Community recipe:** `john-rocky/coreai-model-zoo` exports Qwen3.5 decode-only at S=1, and it depends on its own overlay plus a patched Swift engine. I wrote my own graph instead (`common.py`).
- **Zoo findings that held here:**
  - int4 does not survive on this model; int8 per-block-32 is the floor.
  - The head must use absmax per-block-32 int8. Per-channel quantization of the head is broken on GPU.

## Artifacts (`out/`)

| file | content |
|---|---|
| `qwen3_5_0_8b_ruen_int8.aimodel` | **592 MiB**. Five static functions share one set of weights: `decode` (N=1), `verify` (N=8), `prefill_64`, `prefill_256`, `prefill_1024`. |
| `model.json` | I/O contract (see below) |
| `tokenizer.json` | HF tokenizers byte-level BPE with **ids remapped to the trimmed vocabulary**. It covers vocab, filtered merges and the 33 added tokens, and can be used as-is from Swift. |
| `vocab_map.json` | `new_to_orig[new_id]` = original Qwen id, plus special-token ids and corpus statistics |
| `tokenizer_config.json`, `chat_template.jinja` | Remapped config and the original chat template. Always use the non-thinking form: `<\|im_start\|>assistant\n<think>\n\n</think>\n\n`. |

**Weights.** Every Linear and the tied embedding/lm_head are int8 per-block-32, symmetric absmax, weight-only. The embedding gathers rows from the same int8 table, so it is stored once. The tiny GDN `a_w` matrix (16×1025, with dt_bias folded in) stays fp16. Activations are fp16.

**Size against the 0.35 GB goal.** That goal assumed int4. int4 is not usable on this model (see "Quantization"), so int8 at 592 MiB is the smallest variant that works.

**I/O contract (all functions; fp16 unless noted):**
- **Inputs:**
  - `input_ids` int32 [1,N]
  - `position_ids` int32 [1,N]: absolute positions, with `-1` for padding. Valid tokens come first.
  - `k_cache`, `v_cache` [6,2,4096,256]
  - `conv_state` [18,6144,3]
  - `rec_state` [18,16,128,128]
- **Outputs:**
  - `logits` [1,N,77312]. For `prefill_*` it is [1,1,77312], the last valid token only.
  - `new_k`, `new_v` [6,2,N,256]
  - `new_conv_state`, `new_rec_state`
- **Host loop, per call:**
  - Copy the K/V rows: `k_cache[:, :, p0:p0+n] = new_k[:, :, :n]`, and the same for V. That is one memcpy of n×256 halves per (layer, head).
  - Take the new conv and rec states as whole tensors.
  - Advance `p0 += n`.
  - Cache slots at or beyond p0 are masked inside the graph, so a reset is just p0 = 0 plus zeroed conv/rec states.
- **Caches:** all are plain inputs and outputs, so they can be updated in place, as the project rules require. No Core AI state is used.
- **Rollback:** the GDN state cannot be partially rolled back. Snapshot conv_state and rec_state (9.9 MB) before a speculative `verify` call.
- **Prefill strategy:** use `prefill_1024` pieces, then the smallest bucket that fits the remainder (64 or 256), padded.
- **Stop conditions:** `<|im_end|>` (id in `model.json`) or `<|endoftext|>`, a max_new_tokens cap, and a repetition guard (stop when the last 8 tokens already appeared as an 8-gram). For cleanup, also stop when the JSON array closes.

## 1. Vocabulary trimming
- **Corpus:** 36 M tokens of RU+EN text: opus-100 en-ru subtitles, oasst1 chat, Wikipedia ru/en, and a little Python.
- **Kept: 77,312 of 248,077 tokens.** That is 33 special tokens, 256 byte tokens, 18,117 tokens that are pure Russian words, 129 single-character punctuation tokens, 55,800 corpus tokens seen at least 10 times, and 2,977 tokens added by closing over BPE merge ancestry.
- **Corpus coverage:** 99.63 %.
- **Tokenizer on held-out text:**
  - Round trip is exact for **2453/2453** documents.
  - Chat-template ids are identical to the original tokenizer.
  - Ids are identical in 1622/2453 documents. In the others, rare words split into more pieces: +0.15 % tokens on RU, +0.4–1.2 % on EN, +3.5 % on code.
- **Model:** teacher-forced argmax of the full-vocab model vs the trimmed model is **99.85 %** (14773/14795 positions, fp32).

## 2. Quantization

All rows are measured in PyTorch: teacher-forced argmax agreement against the fp32 trimmed model on held-out RU/EN text.

| config | argmax agree | KL |
|---|---|---|
| int8 per-block-32, everything | 98.1 % | 0.0006 |
| int4 per-block-32, round-to-nearest | 73.4 % | 0.195 |
| int4 per-block-16, round-to-nearest | 76.4 % | 0.138 |
| int4 with any single layer group in int8 (GDN qkv / z / out, attention, MLP, first or last 2 layers) | 73–77 % | 0.13–0.19 |
| int4 GPTQ (`gptq.py`, 96×256 calibration tokens, layer-sequential with cached activations) | **46.7 %** | NaN |

- **GPTQ int4 is worse than round-to-nearest.** One calibration stream went non-finite in each quantized layer, and some eval streams diverged too.
- **No single layer group explains the loss**, so mixing int8 into "sensitive" layers is not an option. This matches the zoo's result.
- **Decision: ship int8 everywhere.**

## 3. Parity (`parity.py`, int8 asset)

Two references:
- **fp32:** the fp32 trimmed PyTorch model, which measures quantization plus conversion error.
- **q-torch:** the same dequantized int8 weights run in fp32 PyTorch, which measures conversion error only.

| check | CPU (`cpu_only`) | GPU (preferred GPU, single attempt, **no crash**) |
|---|---|---|
| teacher-forced argmax vs q-torch (6 docs × 256 = 1536 positions, `verify` chain) | 97.7 % | **99.5 %** |
| teacher-forced argmax vs fp32 | 96.7 % | 98.1 % |
| greedy, 10 prompts × 40 tokens, identical to q-torch | 7/10 | 9/10 |
| greedy identical to fp32 | 7/10 | 5/10 |

- **Where greedy diverges:** the outputs that differ split at tokens 2–20, at near-ties. Example: "Составь список дел" diverges at token 2 on every reference. The text is fluent either way.
- **CPU is less exact than GPU.** I measured that, but did not track down why.
- **The truncated 4-layer fp16 asset matches fp32 to fp16 noise** in every function, padding included: cos ≥ 0.9999 and argmax 100 % (`tests/debug_fns.py`, `tests/debug_one.py`).

## 4. Task quality

### Dictation cleanup
Setup: 20 Russian sentences with fillers, repeats or typos, five of which must stay unchanged. The system prompt asks for a strict JSON edit list, and edits are applied only when `from` is found exactly in the text.

| | Core AI CPU | Core AI GPU | PyTorch fp32 |
|---|---|---|---|
| exact match with the reference | 6/20 | 6/20 | 7/20 |
| valid JSON | 18/20 | 18/20 | 17/20 |
| unchanged sentences left intact | 4/5 | 4/5 | – |
| "meaning changed" (automatic heuristic) | 6/20 | 7/20 | 6/20 |

Reading the CPU outputs by hand, **3 of 20 really change the meaning**:
- dropped "пожалуйста"
- "как бы почти готов" → "как бы готов", which removes "почти" and keeps the filler
- dropped "тебе"

The other flagged cases are failures that leave the meaning intact: typos not fixed, and one garbled edit, "Ну" → "Н". Most remaining misses are no-op edits (`{"from":"Вот, я","to":"Вот, я"}`). The negations ("не согласен", "не в пятницу") were preserved.

**Verdict: Qwen3.5-0.8B is too weak for this task as prompted.** int8 is not the cause, because fp32 scores the same. Before shipping it would need a stronger model, fine-tuning on edit lists, or grammar-constrained decoding together with deterministic filler rules.

### Meeting summary
Input: 1433 prompt tokens (the transcript came out shorter than the planned ~2k). Output was capped at 300 tokens and it hit the cap. The summary is coherent Markdown with 5 points: release 1.4, the leak, localization, long recordings, and sprint tasks with owners. It has two factual slips: the leak is attributed to Дмитрий, and "2 задачи локализации" is wrong. It is too verbose for the cap.

## 5. Timings (int8)
**Call-only timings** (`tests/time_calls.py`): pre-wrapped inputs, no host copies — the Swift case.

| function | CPU | GPU |
|---|---|---|
| decode, N=1 | 26.0 ms → **38 tok/s** | 18.0 ms → **56 tok/s** |
| verify, N=8 | 44.9 ms (178 tok/s) | 32.4 ms (247 tok/s) |
| prefill_256 | 171 ms → **1499 tok/s** | 145 ms → **1763 tok/s** |
| prefill 2048 (2 × prefill_1024), call time | 1369 tok/s | 1974 tok/s |

**Python end-to-end timings** (`parity.py`): wall-clock, including numpy↔NDArray copies of about 60 MB of caches per call, which a Swift caller avoids.

| measure | CPU | GPU |
|---|---|---|
| decode step | 128 ms | 118 ms |
| prefill 256, wall | 291 ms | 266 ms |
| cleanup TTFT, median (300-token prompt) | 860 ms | 642 ms |
| cleanup end-to-end, median (21 output tokens) | 3.3 s | 2.9 s |
| summary, 1433 prompt + 300 output tokens | 40.4 s | 37.7 s |
| load, cold (specialization) | 108 s | 20 s |
| load, warm | ~0 s | 2 s |

**Cleanup latency in Swift, estimated from the call timings:** about 0.55 s on GPU and 0.75 s on CPU (prefill 256+64, then 20 decode steps). Two levers would bring it closer to the 250 ms target:
- Cache the system-prompt prefix: snapshot K/V plus the GDN state after the system prompt, leaving only about 30 user tokens to prefill.
- Prompt-lookup speculation through `verify`, which costs 32 ms for 8 tokens on GPU against 18 ms for one decode step. The function is exported, but the loop was not implemented here.

## Core AI issues found (macOS 27.0)
1. **L2 norm miscomputed.** `x * rsqrt(sum(x*x) + eps)` comes out about √D = 11.2× too large. It looks like it is fused as an RMS norm, i.e. a mean instead of a sum. Workaround: `x / sqrt(sum(x*x) + eps)`. Reproduced by `tests/debug_layers.py`.
2. **SIGSEGV in libBNNS when loading the asset** (CPU backend). It happens when `softplus(a + dt_bias)` is applied to an [N>1, 16] projection plus a [16] parameter.
   - N=1 works.
   - Softplus alone, or the bias add alone, works.
   - Folding the bias into the Linear still crashes.
   - Workaround: fold dt_bias into the weight as an extra input column fed with a constant 1 (`a_w`, 16×1025), and write softplus as `relu(x) + log(1 + exp(-|x|))`.
   - Bisected with `tests/probe_gdn.py` and `tests/probe_ops.py`. Crashes were recorded once per configuration (exit 139): the original 4-function asset, single-function `prefill_64` and `verify` assets, a 1-layer GDN verify, and the probe GDN variants `full`, `full-noconv`, `full-nonorm`, `full-spdt` and `full-linbias`.
3. **The multi-function container is fine.** The earlier load crash was issue 2. Once fixed, a 4-function debug asset and the 5-function int8 asset load and run on CPU and GPU. Weights are stored once: a 5-function asset is the size of a 1-function one.
4. **The GPU path did not crash** on its single attempt with this asset: load, all 5 functions, about 2,000 calls.
5. **AOT compile not measured.** `xcrun coreai-build compile <asset> --platform macOS` without `--architecture` compiles for every Apple chip, at about 5.5 GB each. I stopped it at the coordinator's request after 4 chips. Next time use `--architecture h16g --platform macOS --preferred-compute gpu` (M4).

## Fallback track (b): Qwen3 + official coreai-models / LanguageModelSession
**Not attempted** for lack of time. Points for the decision:
- **Integration.** The official qwen3 recipe plus `CoreAILanguageModel` would give `LanguageModelSession` streaming and `@Generable` guided generation. That directly fixes the invalid-JSON and no-op-edit failures, because it constrains the output to the edit schema. Our own runner would need grammar-constrained decoding written by hand.
- **Size.** Qwen3-0.6B int4 or palettized is the official default, and the zoo reports it holds up there. It would be about 0.35–0.4 GB with the full vocabulary, versus 592 MiB for our int8 Qwen3.5. Vocabulary trimming would not fit the official recipe without patching it.
- **Quality.** Qwen3-0.6B is unlikely to clean Russian better than Qwen3.5-0.8B. Qwen3-1.7B probably would, at about 1 GB in int4.

**Recommendation:** run track (b) next with Qwen3-1.7B (and 0.6B) through `LanguageModelSession` + `@Generable`. Judge it on this same 20-sentence set (`tasks.py`). Keep this Qwen3.5 asset as the summary model and as the "own runner" baseline.

## Leftovers (not deleted: `rm` is refused)
- **`.cache/aot/`, 22 GB.** Partial AOT outputs: `qwen3_5_0_8b_ruen_int8.h13{c,d,g,s}.aimodelc` at 5.5 GB each, plus `compile.log`.
- **Debug assets in `.cache/`:**
  - `dbg_l4_fp16.aimodel` (311 MB)
  - `dbgfns_l4.aimodel` (311 MB)
  - `dbg1_l4_prefill_64.aimodel` (311 MB)
  - `dbg1_l4_verify.aimodel` (311 MB)
  - `dbg1_l1linear_verify.aimodel` (192 MB)
  - `probe_*.aimodel` (about 200 MB in total)
  - `dbg*_ref.np[yz]`
- **Data:**
  - `.cache/corpus/` (330 MB, including an empty `fw2_ru.parquet.part`)
  - `.cache/hf` (1.6 GB checkpoint)
  - `.cache/zoo`, `.cache/apple` (reference clones, 86 MB)
  - `.cache/gptq.log`
  - `.cache/gptq_int4.pt` (2.0 GB, unusable GPTQ weights)
  - `.cache/results/*.json`
- **Core AI specialization caches** in `~/Library/Caches/coreai-cache`: one CPU and one GPU specialization of the int8 asset, plus the debug and probe assets (CPU).
