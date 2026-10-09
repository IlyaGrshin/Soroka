# Parakeet (FastConformer + TDT/RNN-T) → Core AI

> **0.2.5:** the Core AI exporter (`.aimodel`, coreai-torch / coreai-opt) was removed; the model ships as Core ML only (`coreml/export.py`, see `../README.md`). Numbers and commands below that concern `.aimodel` are historical; scripts they name may no longer exist.

One converter covers two checkpoints:

| key | source | decoder | languages | license |
|---|---|---|---|---|
| `parakeet_ultra` | `moondream/parakeet-ultra` (post-trained parakeet-tdt-0.6b-v3) | TDT, durations [0..4] | 25 incl. ru/en, PnC | CC-BY-4.0 |
| `parakeet_unified_en` | `nvidia/parakeet-unified-en-0.6b` (.nemo) | RNN-T | en, PnC; offline + streaming | NVIDIA Open Model License |

Files: `fastconformer.py` (pure-PyTorch re-implementation), `common.py`, `export.py`, `parity.py`,
`ref_check.py` (vs transformers), `nemo_ref.py` (vs NeMo, separate venv in `.cache/nemo-venv`).

```
uv run export.py --model ultra|unified [--variants fp16 int8 int4]
uv run parity.py --model ultra|unified [--units cpu ane]
uv run ref_check.py ultra|v3
.cache/nemo-venv/bin/python nemo_ref.py ../../../Bench/data/tts/en_0*.wav
```

## Checkpoint compatibility / reference implementation

* **Ultra uses the same architecture as `nvidia/parakeet-tdt-0.6b-v3`.** Its `model.safetensors` is in
  the HF-transformers `ParakeetForTDT` layout and has the same `config.json`. Weights are fp16, with
  fp32 norms and biases. The only extra tensors are a small `vad_head.*`, which Photon uses for
  segmentation; we ignore it. It loads directly in `transformers.ParakeetForTDT`. You don't need NeMo
  or Photon.
* We don't load through NeMo or transformers at export time. `fastconformer.py` is an export-friendly
  re-implementation with these traits:
  * batch 1, no pad masks unless a static bucket is used
  * BatchNorm folded into the depthwise conv
  * explicit LSTM cell math
  * a Transformer-XL rel-shift without `-1` reshapes, written as a flat-index slice so `torch.export`
    can handle a dynamic T
  * a constant positional table of 1024 frames (fp32-exact sin/cos; fp16 in-graph sin/cos would be
    wrong for positions above ~100)

  It loads either the HF layout (Ultra, v3) or the NeMo layout (Unified). The differences between the
  two models are `xscaling` (Unified ×32), biases (Unified yes) and vocab (8192+blank vs 1024+blank).
* Validation of the PyTorch re-implementation (fp32):
  * **Ultra vs transformers `ParakeetForTDT` + `generate()`**, 18 TTS clips: encoder max|Δ| ≤ 1e-5,
    greedy token ids identical 18/18. The same holds for `nvidia/parakeet-tdt-0.6b-v3` weights: 18/18.
    Ultra is better than v3 on 2 of the 18 clips ("at 10" vs "attend", ru_11).
  * **Unified vs NeMo 3.0** (`ASRModel.restore_from`, greedy_batch, buffered streaming loop from
    `speech_to_text_streaming_infer_rnnt.py` with `att_context_size_as_chunk=true`), 6 EN clips:
    * front-end max|Δ| 1.4e-4
    * encoder relative max|Δ| 1.3e-6
    * offline ids identical 6/6
    * streaming transcripts identical 6/6 for each of 560 ms, 160 ms and 1120 ms

## Front-end (Swift side; not in the graph)

`out/<model>/frontend.json`, `mel_filters.f32` (LE float32 [128, 257]) and `window.f32`
([400]). The spec is the same for both models (NeMo `AudioToMelSpectrogramPreprocessor`):

| field | value |
|---|---|
| sample_rate | 16000 |
| n_fft | 512 |
| win_length | 400 |
| hop_length | 160 |
| n_mels | 128 |
| window | `hann_symmetric` (torch `periodic=False`, zero-padded to 512, centred) |
| center / pad_mode | `true` / `constant` (zeros) |
| power | 2.0 |
| log_type / log_offset / log_clamp_min | `ln` / 2^-24 (additive) / null |
| normalize | `per_feature` |
| preemphasis | 0.97 |
| dither | 0 |
| mel | slaney (librosa) |

The schema can't express these, so they're listed in `frontend.json -> not_expressible_in_schema`:

* Pre-emphasis comes before centering, with y[0] = x[0].
* **Only the first N//160 frames are valid.** The STFT yields 1 + N//160 frames; drop the extra one.
* Per-feature mean and **unbiased** std (÷(T−1)) are taken over the valid frames: (x − μ)/(σ + 1e-5).
* For streaming, the front-end and its normalisation statistics are recomputed on each
  [left|chunk|right] window, as in NeMo.

The numpy reference is `common.log_mel`. It matches transformers within 1.2e-4 and NeMo within 1.4e-4.

## Exported assets

Each `.aimodel` holds multiple functions. Weights are shared between functions: the Unified asset
has 8 encoder entry points and is still 1.2 GB. I/O is fp16, except `token`, `length` and
`att_context`, which are int32. Full I/O is in `out/<model>/model.json`.

| function | inputs | outputs | notes |
|---|---|---|---|
| `encoder` | `features` [1,128,T], T ∈ [9, 8192] | `encoded` [1,640,T'] | dynamic; T' = 3×((t−1)//2+1) ≈ ceil(T/8); already multiplied by the joint's encoder linear |
| `encoder_5s` / `_15s` / `_30s` | `features` [1,128,500\|1500\|3000] zero-padded, `length` [1] | `encoded` [1,640,63\|188\|375] | **static buckets for the ANE**; pad-masked in subsampling, attention keys and conv, so output equals `encoder` on the unpadded input |
| `decoder` | `token` [1,1], `h` [2,1,640], `c` [2,1,640] | `decoder_out` [1,640], `h_out`, `c_out` | one LSTM step; start = blank_id with zero state |
| `joint` | `encoder_frame` [1,640], `decoder_out` [1,640] | `token_logits` [1,V+1] (+ `duration_logits` [1,5] for TDT) | relu(sum) → linear |
| `encoder_stream` (Unified) | `features` [1,128,T], `att_context` int32 [3] = (left, chunk, right) | `encoded` [1,640,T'] | dynamic; NeMo `chunked_limited_with_rc` mask computed in-graph, so any latency works |
| `encoder_stream_{560ms,160ms,1120ms}` (Unified) | `features` [1,128,616\|576\|672], `length` | `encoded` [1,640,77\|72\|84] | static windows with (70,2,5), (70,1,1), (70,7,7) baked in |

* Decoder state is passed as explicit tensors, not Core AI states.
* The streaming encoder recomputes its left context (NVIDIA's buffered streaming), so there is no
  encoder cache.
* Decoding (`model.json -> decoding`):
  * TDT greedy: blank with duration 0 → 1; max 10 symbols per frame.
  * RNN-T greedy: max 10 symbols per frame.
* The streaming loop is in `model.json -> streaming`, ported from NeMo's `StreamingBatchedAudioBuffer`.
  The first hop takes (chunk+right)·1280 samples; later hops take chunk·1280. The buffer is capped at
  (L+C+R)·1280. Decode `encoded[left_frames : left_frames+chunk]`, or up to the end on the final hop,
  and carry `(decoder_out, h, c)` across hops.
* `vocab.json` = {pieces, blank_id, word_boundary "▁", special_ids, durations (TDT)}.
  Ultra: 8192 pieces, blank 8192. Unified: 1024 pieces, blank 1024.

### Sizes (`du -sh`)

| model | fp16 | int8 | int4 |
|---|---|---|---|
| parakeet_ultra | 1.2G | 613M | 358M |
| parakeet_unified_en | 1.2G | 607M | 353M |

Quantisation (coreai-opt 0.3.0, weight-only PTQ, no calibration):

* **int8:** `w8`, per-output-channel.
* **int4:** `w4_per_block(block_size=32)` for the encoder linears and pointwise convs. These stay at
  int8 per-channel:
  * depthwise convs and the 1-input-channel subsampling conv
  * decoder and joint (small, and accuracy-critical)

Export peak RSS is 5–8 GB, at about 1.5–2.5 min per variant.

## Parity and accuracy

The test audio is `Bench/data/tts/*.wav` (macOS `say` Milena/Samantha; refs `ref_text`).
Ultra is scored on 12 ru + 6 en clips, and Unified on the 6 en clips. CER/WER use lowercase with
punctuation stripped. Core AI runs in a child process, with inputs validated against each function's
descriptor. The decoder, joint and dynamic functions run with `cpu_only()`.

### Parakeet Ultra (TDT)

| | encoder max\|Δ\| (rel) | dec/joint max\|Δ\| | joint argmax | ids == torch | CER | WER |
|---|---|---|---|---|---|---|
| PyTorch fp32 | – | – | – | – | 2.32% | 3.53% |
| fp16 (CPU) | 0.71 (0.19); typical per-frame 0.01, mean 0.002 | 0.037 / 0.19 | 100% | 17/18 | 2.22% | 4.12% |
| fp16 static bucket on ANE | 0.22 | | | 18/18 | 2.32% | 3.53% |
| int8 (CPU) | 2.6 | 0.094 / 0.59 | 100% | 18/18 | 2.32% | 3.53% |
| int4 (CPU) | 2.7 | 0.094 / 0.59 | 100% | 15/18 | 1.92% | 3.53% |

* The fp16 error is larger than torch-fp16 on CPU (0.009). It concentrates on a few frames near
  utterance ends.
* The fp16 and int8 differences flip one EN clip ("at 10" ↔ "attend"; v3 makes the same mistake).
* int4 changes are benign: "десять" vs "10", one comma, "Как" capitalised.

Hypotheses (torch fp32, the same as all variants apart from the flips above):

* "Привет, как у тебя дела?"
* "Давай созвонимся завтра в 10 утра и обсудим план релиза."
* "Мне нужно отправить отчет до пятницы, но данных пока не хватает."
* "Встреча переносится на вторник, 15 октября."
* "Сегодня мы выпустили новую версию приложения для macOS."
* "Let's schedule a call tomorrow at 10 to discuss the release plan."
* full list: `.cache/parity_ultra.log`

### Parakeet Unified EN (RNN-T)

| | encoder max\|Δ\| (rel, mean) | ids == torch | offline CER / WER | stream 560 ms | stream 160 ms | stream 1120 ms |
|---|---|---|---|---|---|---|
| PyTorch fp32 (== NeMo) | – | – | 1.27% / 5.17% | 2.55% / 6.90% | 5.41% / 10.34% | 2.55% / 6.90% |
| fp16 | 0.033 (0.008, 0.0025) | 6/6 | 1.27% / 5.17% | 2.55% / 6.90% (6/6 identical; static window 5/6) | 5.41% / 10.34% | 2.55% / 6.90% |
| int8 | 0.14 (0.03, 0.0044) | 6/6 | 1.27% / 5.17% | 2.55% / 6.90% | 5.41% / 10.34% | 2.55% / 6.90% |
| int4 | 0.85 (0.18, 0.032) | 6/6 | 1.27% / 5.17% | 2.23% / 3.45% | 3.50% / 8.62% | 2.23% / 3.45% |

* Static buckets and static streaming windows give the same transcripts as the dynamic functions,
  except one fp16 flip, in the 560 ms static window.
* The decoder's `decoder_out` max|Δ| is 0.05–0.08, and joint argmax agreement is 100% for all variants.
* The streaming errors are mostly the first word ("the build…" vs "Build…") and the last word of
  en_05 at 160 ms ("…for the first." with `milestone` lost). That loss reproduces in NeMo itself.

## Timings (indicative)

Timings are medians of 20 runs on an M4 with 24 GB, with other converters running at the same time.
The ~5 s clip is 63 encoder frames, and the ~15 s clip is 188 frames. GPU and "default"
specialisations were **not** run, because the GPU / MPSGraph path crashed Python on this machine
(coordinator instruction). "ANE" means preferred Neural Engine, used only for the static encoder
buckets.

| asset | unit | enc 5 s dyn / static | enc 15 s dyn / static | decode loop 5 s / 15 s | decoder step / joint |
|---|---|---|---|---|---|
| ultra fp16 | CPU | 157 / 167 ms | 573 / 449 ms | 81 / 252 ms | 1.4 / 0.9 ms |
| ultra fp16 | ANE (static) | – / **67 ms** | – / **167 ms** | 58 / 167 ms | 0.85 / 0.6 ms (CPU) |
| ultra int8 | CPU | 130 / 95 ms | 454 / 493 ms | 73 / 213 ms | 1.2 / 0.65 ms |
| ultra int8 | ANE (static) | – / 78 ms | – / 199 ms | 73 / 241 ms | |
| ultra int4 | CPU | 104 / 81 ms | 259 / 189 ms | 45 / 120 ms | 0.5 / 0.4 ms |
| ultra int4 | ANE (static) | – / 122 ms | – / 327 ms | 45 / 137 ms | |
| unified fp16 | CPU | 69 / 57 ms | 195 / 137 ms | 34 / 92 ms | 0.37 / 0.17 ms |
| unified fp16 | ANE | **failed: ENOSPC** (disk full while compiling, `LLVM ERROR: No space left on device`); not retried | | | |
| unified int8 | CPU | 79 / 47 ms | 207 / 120 ms | 33 / 133 ms | 0.57 / 0.22 ms |
| unified int8 | ANE (static) | – / 70 ms | – / 199 ms | 91 / 229 ms | |
| unified int4 | CPU | 87 / 79 ms | 226 / 185 ms | 37 / 126 ms | 0.49 / 0.20 ms |
| unified int4 | ANE (static) | – / 127 ms | – / 346 ms | 66 / 150 ms | |

Reference: PyTorch fp32 on CPU takes 0.6–2.6 s for the encoder.

**Unified streaming: encoder compute per hop**, steady-state full window, dynamic / static:

| config | hop period | fp16 CPU | int8 CPU | int8 ANE static | int4 CPU |
|---|---|---|---|---|---|
| 560 ms = (70, 2, 5), 6.16 s window | every 160 ms | 85 / 71 ms | 131 / 61 ms | 92 ms | 126 / 97 ms |
| 160 ms = (70, 1, 1), 5.76 s window | every 80 ms | 86 / 69 ms | 109 / 82 ms | 101 ms | 118 / 92 ms |
| 1120 ms = (70, 7, 7), 6.72 s window | every 560 ms | 95 / 72 ms | 122 / 112 ms | 106 ms | 118 / 97 ms |

* The 560 ms and 1120 ms configs are real-time with margin, even under load: about 0.45× and 0.13×
  of the hop period.
* The 160 ms config re-encodes the whole window every 80 ms and is only borderline (~70–100 ms).
  You can shrink left context, use a bigger chunk, or use the 560 ms config.

Decode-loop cost:

* Each joint call is ~0.2–1 ms and each decoder call ~0.4–1.4 ms.
* A 15 s utterance takes 90–250 ms of decode loop, which is comparable to the encoder.
* Batching the joint over frames or fusing decoder+joint would be the next optimisation.
* In these Python numbers, the loop includes per-call Python and NDArray overhead.

ANE load and specialisation time was 37–90 s on first load for fp16/int8, and is cached afterwards.
The ANE gains are mixed under contention:

* fp16 Ultra static is about 2.5× faster than CPU.
* int8 is roughly on par with CPU.
* int4 is slower on the ANE than on the CPU, probably because block-int4 is dequantised.

## Limitations / notes

* **Crash and failure log:**
  * No Core AI crashes (SIGTRAP) occurred in these runs.
  * One failure: `parakeet_unified_en_fp16.aimodel` with preferred Neural Engine. The worker died
    with `LLVM ERROR: IO failure on output stream: No space left on device` while specialising,
    because the disk was full (`~/Library/Caches/coreai-cache` had reached ~79 GB). It was not retried.
  * The GPU and default compute units were deliberately not exercised.
* Dynamic-shape functions are meant for CPU. Use the static buckets (`encoder_5s/15s/30s`,
  `encoder_stream_*`) on the ANE. Longer audio needs chunking: the positional table covers 1024
  encoder frames (81.9 s), and the 30 s bucket is the largest static one.
* Static buckets need correct `length`. Pad features with zeros after the N//160 valid frames. This
  is *not* NeMo's batched-padding behaviour, which leaks padding into the last subsampled frame; it
  matches NeMo batch-1 unpadded exactly.
* Streaming:
  * There's no NeMo DCC ("dynamic chunked convolution") at inference: NeMo main stores
    `conv_context_style: dcc` but never uses it at inference, so convolutions are full-context within
    the window, matching NeMo.
  * The mask alignment needs `left % chunk == 0`, which holds for all exported contexts.
  * During ramp-up the window is shorter. Use the dynamic `encoder_stream`, or the static window with
    `length`; both give identical results here.
* The Ultra VAD head (`vad_head.*`, Photon's segmenter) is not exported.
* Ultra is TDT. Duration overshoot across chunk boundaries is supported in `common.greedy_decode`
  (state carries `t − T`), but Ultra is offline-only here: no streaming entry point was requested.
* fp16 Core AI encoder error for Ultra (max 0.7 on single frames) is well above torch-fp16. The
  cause is likely fp16 accumulation with large FastConformer activations (up to ~480). It is harmless
  on the test set; int8 outputs agree with torch 18/18.
* Disk and cache: `.cache/` holds about 14 GB (HF downloads, the extracted `.nemo`, the NeMo venv and
  clones). Core AI specialisations are cached under `~/Library/Caches/coreai-cache`, at about
  1–4 GB per asset × unit.
