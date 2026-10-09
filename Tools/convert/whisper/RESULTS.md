# Whisper large-v3-turbo → Core AI (reference baseline)

> **0.2.5:** the Core AI runtime and this directory's exporter (`.aimodel`, coreai-torch / coreai-opt) were removed; only this record of the measurements remains. Everything below is historical.

Run 2026-10-05 on an M4 (24 GB) with macOS 27. `coreai-torch 0.4.3`, `coreai-opt 0.3.0`, `coreai-core 1.0.0b3`, torch 2.13, transformers 4.57.3.
Other heavy jobs were running on the machine at the same time, so treat the timings as rough.

```sh
uv sync
uv run export.py --variants fp16 int4 --sidecars      # openai/whisper-large-v3-turbo
uv run export.py --model turbo_ru --variants int4      # dvislobokov/whisper-large-v3-turbo-russian
uv run parity.py --variants fp16 int4 --runs 10        # CPU only (see "Crashes")
uv run parity.py --model turbo_ru --variants int4
```

## Starting point
`apple/coreai-models` has a Whisper recipe in `models/whisper/export.py`. It is one function that runs `input_features + decoder_input_ids → logits`, with no KV cache, so it re-runs the encoder for every token. Its Swift `CoreAISpeech.WhisperDecoder` expects an `encoder.aimodel` plus a `decoder.aimodel` that has `keyCache`/`valueCache` states, but the repo has no exporter that produces those files.

I reused the recipe's loading and export path (`AutoModelForSpeechSeq2Seq`, `torch.export`, `get_decomp_table`, `TorchConverter`). On top of it I added:
- a split into `encoder`, `cross_kv` and `decoder`
- a KV cache
- weight-only quantization with `coreai-opt`
- `cast_fp32_to_fp16`

## Artifacts (`out/`)
| file | fp16 | int4 (per-block 32, weight-only) |
|---|---|---|
| `whisper_large_v3_turbo_<v>_encoder.aimodel` | 1215 MiB | 345 MiB |
| `whisper_large_v3_turbo_<v>_cross_kv.aimodel` | 25 MiB | 7.1 MiB |
| `whisper_large_v3_turbo_<v>_decoder.aimodel` | 303 MiB | 86 MiB |
| **total** | **1.51 GiB** | **438 MiB** |
| `whisper_large_v3_turbo_ru_int4_*` (RU fine-tune) | – | 438 MiB (same split) |

- **int8** was not built. It was optional, and the coordinator asked for fp16 + int4 only. `export.py --variants int8` exists but has not been run.
- **Each function is its own `.aimodel`**, with one function called `main`. A single 3-entrypoint asset crashed the runtime at load (see below).
- **int4** uses `QuantizerConfig.presets.w4_per_block(block_size=32)` in EAGER mode. It covers every Linear and the token embedding. The lm_head is an untied copy of the embedding, so it is quantized separately.
- **Stale files to delete by hand.** `rm -rf` was refused in this session, so two files remain: `out/whisper_large_v3_turbo_fp16.aimodel` (the old combined build, broken) and `out/whisper_large_v3_turbo_dbgfp32_decoder.aimodel` (a debug build).

Sidecar files:
- **`frontend.json`** gives the exact Whisper log-mel recipe:
  - pad or truncate the audio to 480000 samples
  - STFT with n_fft 400, hop 160, periodic Hann window, `center=True`, reflect padding
  - power 2; keep 3001 frames and drop the last one, giving 3000
  - slaney mel filters with slaney norm, 0–8 kHz
  - `log10(max(mel, 1e-10))`, then `max(x, global_max - 8)`, then `(x + 4) / 4`
  - The numpy re-implementation (`common.log_mel`) matches the HF `WhisperFeatureExtractor` to within 4e-5.
- **`mel_filters.f32`**: float32 LE, shape [128, 201].
- **`tokenizer.json`**: HF byte-level BPE. It is identical for the RU fine-tune.
- **`special_tokens.json`**:
  - eot 50257, sot 50258, ru 50263, en 50259, transcribe 50360, notimestamps 50364
  - `prompt_ru` and `prompt_en`
  - `suppress_tokens` and `begin_suppress_tokens`
- **`model.json`**: the IO contract for every function plus the greedy decoding loop, for the Swift port.

### IO contract (all fp16 unless noted)
- **`encoder`**: `input_features` [1,128,3000] → `encoder_hidden_states` [1,1500,1280]
- **`cross_kv`**: `encoder_hidden_states` → `cross_k`, `cross_v` [4,20,1500,64]. Run it once per utterance.
- **`decoder`** handles one token per call and has fully static shapes:
  - Inputs: `input_ids` int32 [1,1], `position_ids` int32 [1,1], `cross_k`, `cross_v`, `k_cache`, `v_cache` [4,20,448,64]
  - Outputs: `logits` [1,1,51866], `new_k`, `new_v` [4,20,1,64]
  - The caller copies `new_k`/`new_v` into cache slot p. The 4-token prompt (sot, lang, transcribe, notimestamps) takes 4 calls.

## Parity and accuracy (CPU, `SpecializationOptions.cpu_only()`)
Test set: 12 ru + 6 en TTS clips (`Bench/data/tts`). The forced prompt is `<|sot|><|lang|><|transcribe|><|notimestamps|>`, decoding is plain greedy argmax with no suppression, and the reference is PyTorch fp32 on CPU.

Before scoring, text is lowercased, ё→е and punctuation is stripped. Numbers are **not** normalized: base Whisper writes "10" where the reference says "десять", so most of its CER comes from digits.

Column notes:
- **cos** is the minimum cosine similarity between the Core AI and PyTorch encoder outputs, over all clips.
- **argmax agree** is teacher-forced: the decoder is fed PyTorch's tokens and its argmax is compared at each step.
- **= torch** counts clips where the greedy output matches PyTorch exactly.

| model / variant | encoder max \|Δ\| (rel) / cos | decoder argmax agree | = torch | CER ru | WER en |
|---|---|---|---|---|---|
| turbo – PyTorch fp32 | – | – | – | 3.69 % | 1.72 % |
| turbo fp16 | 7.82 (0.75) / 0.976 | **100 %** (318 tok) | 18/18 | 3.69 % | 1.72 % |
| turbo int4 | 13.3 (1.31) / 0.668 | 99.06 % | 15/18 | 3.98 % | 3.45 % |
| turbo_ru – PyTorch fp32 | – | – | – | 0.88 % | 8.62 % |
| turbo_ru int4 | 10.4 (0.99) / 0.824 | 99.07 % (323 tok) | 15/18 | 1.33 % | 8.62 % |

The encoder's max |Δ| is large because a few encoder output channels have very large values. Those outlier channels inflate the max even though decoding is unaffected. For fp16, every hypothesis is identical to PyTorch. The int4 differences are small wording changes, for example "the new version" → "a new version", "хлеб" → "хлеп" and a dropped "в".

The RU fine-tune (`dvislobokov/whisper-large-v3-turbo-russian`, Common Voice 17, MIT licence) has exactly the same architecture, tokenizer and mel filters. It writes numbers as words, which suits these references: CER ru is 1.33 % at int4. Its English is worse, and it drops the final period.

Full hypotheses are in `.cache/logs/parity_*_cpu.log` and `.cache/results/*.json`.

## Timings (CPU only, median of 10, Python driver)
| variant | encoder (30 s window) | cross_kv | decode step | total 3 s clip (14 tok) | total 12 s clip (57–58 tok) |
|---|---|---|---|---|---|
| turbo fp16 | 1721 ms | 30 ms | 37 ms | 2575 ms | 4150 ms |
| turbo int4 | 1944 ms | 30 ms | 37 ms | 2275 ms | 4158 ms |
| turbo_ru int4 | 2040 ms | 33 ms | 45 ms | 2771 ms | 5044 ms |

"Total" covers the front-end (numpy), encoder, cross_kv, the 4 prompt steps and greedy decoding up to eot.

The decode step includes the Python cost of re-wrapping the explicit cache. `NDArray(np)` copies its source and `NDArray.numpy()` returns a copy, so each step copies 2 × 4.6 MB. A Swift caller writing rows straight into its buffers would avoid this.

The encoder always processes the full 30 s window, so it dominates and does not depend on clip length. int4 does not help the encoder on CPU: decompressing the weights costs about as much as reading fp16.

Numbers from runs that are no longer allowed (indicative only):
- **GPU-preferred**, fp16, old combined build, finished without crashing: encoder 1276 ms, decode step 16–17 ms, total 3 s = 1550 ms, total 12 s = 2439 ms, 100 % argmax agreement.
- **ANE-preferred**, standalone fp16 encoder file, dummy input, ran once without crashing: about 845 ms per call.

## Crashes and workarounds
These are recorded once each and were not rerun. The coordinator traced the crash dialogs to this folder.

1. **Combined 3-function asset with `AIModel.load` default specialization: SIGSEGV (exit -11/139), 4 runs: 02:13, 02:14, 02:17 and 02:27.**
   - Before the crash the log shows `anec.scaled_elementwise op inferred type memref<1x1500x1500x1280xf16> incompatible with memref<1x1x1500x1280xf16>` in the encoder.
   - That comes from HF's rank-2 positional-embedding add, which I fixed by re-implementing the encoder with a `[1,1500,1280]` add.
   - The log then shows `ANE Program load failed — no memory (transient...)` and the process segfaults.
   - Even after the fix, default specialization of the standalone encoder and cross_kv returns `Program load failed — no memory` (exit 1).
2. **Combined asset with preferred Neural Engine: SIGABRT (exit -6/134), twice at about 02:22 and 02:26.**
   - Failed assertion `MPSGraphExecutable.mm:6428: Error: MLIR pass manager failed`.
   - Message: `'mpsx.ane' op Region input 1 was not rank-4 or rank-5` / `Legalization failed`.
   - This is the GPU/MPSGraph fallback of the ANE path. At that point the decoder had a dynamic token length T plus Core AI state, and its tensors are rank 2/3.
3. **Crashes at 02:52 that the coordinator attributed to this folder.** At that time I was only running `cpu_only` parity workers, which all exited 0, and a tiny `NDArray` copy-semantics check. I could not reproduce or explain these crashes from here.
   - **Policy now:** `parity.py` only accepts `--units cpu`. ANE, GPU and default specializations are refused in code.

**Workarounds in the shipped export:**
- one function per file
- static shapes everywhere (the decoder handles T = 1)
- CPU-only specialization
- explicit KV-cache tensors instead of Core AI state

**Core AI CPU backend bugs found:**
- **Batched matmul with K = 1 is computed wrong.** `onehot[448,1] @ k[20,1,64]` gives garbage, while the same graph is correct on GPU.
  - Only slot 0 survived, and greedy decoding looped ("пожалуйста, пожалуйста, ...").
  - Fix: write the cache slot with `where(slot_mask, k_row, cache)`.
  - `index_copy_`/`index_put` fail to convert when the index is dynamic ("only supports dynamic batch dimension"), and a `.item()` dynamic slice fails with "Unsupported ATen op: sym_max".
- **The stateful KV-cache variant was wrong on CPU.** With `state_names=[k_cache, v_cache]`, the state came back with only the latest slot written. This was probably the same matmul bug, but I did not retest it after the fix because the coordinator asked for explicit tensors.

## WhisperKit Core ML reference
`argmaxinc/whisperkit-coreml/openai_whisper-large-v3-v20240930_turbo_632MB` is downloaded to `.cache/whisperkit-coreml/`. Its total size is **616 MiB** (630,596 KiB):

| component | size |
|---|---|
| AudioEncoder.mlmodelc | 410 MiB |
| TextDecoder.mlmodelc | 194 MiB |
| TextDecoderContextPrefill.mlmodelc | 12 MiB |
| MelSpectrogram.mlmodelc | 0.4 MiB |

How it would be invoked: add the Swift package `https://github.com/argmaxinc/WhisperKit` (product `WhisperKit`), then:
```swift
let pipe = try await WhisperKit(WhisperKitConfig(model: "large-v3-v20240930_turbo_632MB",
                                                 modelFolder: "<path to the folder above>",
                                                 computeOptions: ModelComputeOptions(audioEncoderCompute: .cpuAndNeuralEngine,
                                                                                     textDecoderCompute: .cpuAndNeuralEngine),
                                                 download: false))
let opts = DecodingOptions(task: .transcribe, language: "ru", temperature: 0,
                           usePrefillPrompt: true, withoutTimestamps: true)
let text = try await pipe.transcribe(audioPath: wavPath, decodeOptions: opts).map(\.text).joined()
```
WhisperKit computes the mel spectrogram in its own Core ML model and runs the encoder and decoder on the ANE, with a stateful KV cache on macOS 15 and later. I did not run it here.
