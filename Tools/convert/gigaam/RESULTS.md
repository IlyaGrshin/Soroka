# GigaAM-v3 e2e_ctc → Core AI

> **0.2.5:** the Core AI exporter (`.aimodel`, coreai-torch / coreai-opt) was removed; the model ships as Core ML only (`coreml/export.py`, see `../README.md`). Numbers and commands below that concern `.aimodel` are historical; scripts they name may no longer exist.

Source: `ai-sage/GigaAM-v3`, revision `e2e_ctc`. MIT license. 220.9 M params: a 16-layer Conformer (d=768, rotary attention, conv1d subsampling ×4) with a CTC head over 256 SentencePiece pieces plus a blank. It outputs punctuated, normalized Russian text: digits, `%`, `°C`, `₽`, `кг`.

Toolchain: Python 3.13 (`coreai-opt` 0.3.0 requires `<3.14`), torch 2.13.0, coreai-torch 0.4.3, coreai-core 1.0.0b3, coreai-opt 0.3.0, macOS 27 OS Core AI runtime, Apple M4.

Scripts: `export.py` (conversion and spec files), `parity.py` (accuracy and timing), `common.py` (shared code).

## Assets (`gigaam/out/`)

| file | weights | size (du -sh) | functions |
|---|---|---|---|
| `gigaam_v3_e2e_ctc_fp16.aimodel` | fp16 | 422M | `main` (dynamic T) |
| `gigaam_v3_e2e_ctc_int8.aimodel` | int8 per-channel symmetric (`QuantizerConfig.presets.w8`) | 213M | `main` (dynamic T) |
| `gigaam_v3_e2e_ctc_int4.aimodel` | int4 per-block (32) symmetric (`presets.w4_per_block`); depthwise convs and the CTC head use int8 | 120M | `main` (dynamic T) |
| `gigaam_v3_e2e_ctc_pal4.aimodel` (extra) | 4-bit k-means LUT, one palette per 16 output channels (`KMeansPalettizerConfig.presets.w4`); CTC head stays fp16 | 108M | `main` (dynamic T) |
| `gigaam_v3_e2e_ctc_fp16_ane.aimodel` (extra) | fp16, static shapes for the Neural Engine | 422M (weights shared) | `main_s5`, `main_s10`, `main_s15`, `main_s20`, `main_s30` |

All variants use weight-only compression, and activations are fp16. No calibration data was needed.

### I/O contract

- Input `features`: float16 `[1, 64, T]`, a log-mel spectrogram (front-end below).
  - Dynamic assets accept T in [16, 4000], which is 0.17 s to 40 s. 0.5 s gives 49 frames and 30 s gives 2999.
  - In `fp16_ane`, `main_sN` takes exactly T = 1 + (N·16000 − 320) // 160: 499, 999, 1499, 1999 and 2999.
- Output `logits`: float16 `[1, T', 257]`. These are CTC log-softmax values, not raw logits (the name was kept for the Swift side).
  - T' = ((T−1)//2+1 −1)//2 + 1, i.e. ≈T/4. Each output frame is 40 ms.
  - The blank id is 256.
- The batch dimension is fixed at 1, and no length or mask input exists. For a batch of one there is no padding inside the graph, so the masks were removed (`EncoderCTC` in `common.py`).

### fp16_ane usage

1. Zero-pad the audio, not the features, up to the smallest bucket (N·16000 samples).
2. Compute features and call `main_sN`.
3. Decode all output frames.

Trailing silence did not hurt in PyTorch tests: 10 s and 30 s zero or noise padding gave 9 of 10 transcripts identical, and the other one was better. Decode the full output, not just the frames that cover real audio: the model often emits the final `.`/`?` a few frames after speech ends. For audio longer than 30 s, chunk it.

## Front-end (not in the graph; Swift reproduces it with Accelerate)

The machine-readable spec is `out/frontend.json`. The arrays are `out/window.f32` (float32 LE, [320]) and `out/mel_filters.f32` (float32 LE, row-major [64, 161]).

| parameter | value |
|---|---|
| audio input | 16 kHz mono float PCM in [−1, 1] (int16/32768). No dither, pre-emphasis or DC removal. |
| framing | n_fft 320, win_length 320, hop 160, `center=false`, no padding. Frames = 1 + (N − 320)//160. |
| window | Hann periodic, rounded to bfloat16 as stored in the checkpoint. Use `window.f32`. |
| spectrum | power = \|rfft(frame·window, 320)\|², 161 bins, unnormalized |
| mel | 64 bands, HTK scale, no norm, 0 to 8000 Hz. Use `mel_filters.f32` (also bf16-rounded from the checkpoint): `mel = F · power`. |
| log | `ln(clamp(mel, 1e-9, 1e9))` |
| normalization | none (no per-utterance mean/variance) |

The checkpoint's window and filterbank are bf16-rounded, not textbook float32 values. Textbook float32 values give a log-mel max diff of about 0.06. With the exported arrays, the numpy front-end in `common.log_mel` matches torchaudio to within 5e-4 on real audio (7e-6 on noise).

**Can the front-end go inside the graph?** STFT itself is not needed: with `center=false` and n_fft = win = 320, the front-end is one strided conv1d against a [322, 1, 320] DFT basis, then a square, a matmul and a log. All of these ops convert. I left it out because the task asked for a `features` input and Swift needs only ~3 ms per 15 s with vDSP. Doing it in fp16 would also need care: power can reach about 2.5e4, and the 1e-9 clamp underflows in fp16, so that part would have to stay fp32. It can be added later as an `audio` function if wanted.

## Vocabulary (`out/vocab.json`)

`pieces[id]` lists all 256 SentencePiece pieces. `blank_id` is 256, `unk_id` is 0, and `space_marker` is `"▁"`.

Greedy decoding:
1. Take the argmax of each frame.
2. Collapse consecutive repeats.
3. Drop the blank id (and `<unk>`).
4. Concatenate the pieces.
5. Replace `▁` with a space and trim.

This reproduces `sentencepiece.decode` exactly on every test sentence.

## Parity and end-to-end accuracy (`parity.py`)

- Test audio: 10 Russian sentences from `say -v Milena`, converted to 16 kHz with `afconvert`. They cover numbers, dates, times, percentages, currency, units and punctuation.
- References are the written form that the e2e model is trained to emit.
- CER uses lowercase, ё→е, no punctuation, and digit groups joined.
- Numeric parity compares the PyTorch fp32 encoder and head against each asset, on identical features from the numpy front-end.
- Text decoding is end to end: numpy front-end, `.aimodel`, then greedy CTC.

| variant | max \|Δ\| log-prob, all classes | max \|Δ\| top-1 log-prob | argmax agreement (1084 frames) | CER vs reference | transcripts identical to PyTorch |
|---|---|---|---|---|---|
| PyTorch fp32 | — | — | — | 2.15 % | — |
| fp16 | 0.548 | 0.077 | **100.00 %** | 2.15 % | 10/10 |
| int8 | 13.7 | 0.60 | 99.72 % | 2.15 % | 10/10 |
| int4 (block 32) | 20.7 | 0.57 | 90.50 % | 1.93 % | 9/10 |
| pal4 | 16.7 | 0.74 | 95.76 % | 1.93 % | 9/10 |
| fp16_ane (padded, ANE) | 45440 ¹ | 0.67 | 94.28 % ² | 1.93 % | 9/10 |

¹ On the ANE, log-softmax saturates for very unlikely classes, which come out as about −45440 instead of about −15 to −50. The argmax and the top-1 probabilities are unaffected. If you need probabilities, clamp them, e.g. max(lp, −100).

² Compared on the frames that cover real audio. The remaining mismatch comes mostly from the padding changing the attention context, not from the ANE: the same asset on the GPU gives 100 % agreement on a padded clip against PyTorch with the same padding.

In every "differs" case the change was "2025 гда" → "2025 года": the quantized and padded variants fix an fp32 typo. All CER errors in every variant come from normalization choices ("-12°C" vs "-12°", "3 500 ₽" vs "3500 рублей"), plus that typo and ":" → ",".

Sample hypotheses (fp16 = PyTorch):
```
Встреча перенесена на 15 марта 2025 гда в 14:30.
Пожалуйста, купи молоко, хлеб, яйца и 2 кг яблок.
Температура воздуха опустилась до -12°C.
Сколько стоит билет до Санкт-Петербурга? Около 3 500 ₽.
В 2024 году компания выросла на 37%.
```

## Latency (Apple M4, median of 20 runs after 3 warm-ups, model call only)

The clean numbers below come from runs while the machine was mostly idle. The final `parity.py` run happened while other conversion jobs held the load average at about 20–30, and its numbers were 1.3–2× slower across the board. RTFx = audio seconds / inference seconds. The numpy front-end adds about 3 ms per 15 s clip.

### Dynamic-shape assets (`main`)

| variant | default | cpu_only | preferred neural engine | preferred GPU |
|---|---|---|---|---|
| fp16 5 s / 15 s | 28.5 / 70.1 ms (RTFx 176 / 214) | 26.8 / 75.9 | 28.6 / 70.2 | 28.0 / 74.5 |
| int8 | 38.0 / 88.3 (132 / 170) | 27.6 / 76.2 | 33.9 / 87.7 | 34.8 / 89.0 |
| int4 | 57.8 / 165.3 (87 / 91) | 35.7 / 90.6 | 58.5 / 168.4 | 60.6 / 174.0 |
| pal4 | 60.2 / 157.2 (83 / 95) | 26.9 / 77.6 | 60.9 / 162.9 | 61.5 / 162.2 |

### Static-shape assets (`main_s5` / `main_s15`)

| variant | SpecializationOptions.default() | cpu_only | preferred neural engine | preferred GPU |
|---|---|---|---|---|
| **fp16_ane** | 24.6 / 66.9 | 28.7 / 80.6 | **8.0 / 28.9 ms (RTFx 625 / 519)** | 24.2 / 69.6 |
| int8 static | 37.5 / 166.7 | 28.6 / 84.7 | 33.7 / 577 | 32.6 / 90.2 |
| pal4 static | 68.6 / 215.3 | 40.1 / 134.8 | 62.9 / 533 | 57.9 / 158.1 |
| int4 static | 61.0 / 211.9 | 27.0 / 102.2 | 78.3 / 607 | 109.3 / 237.0 |

For reference, PyTorch fp32 eager on CPU took 205 / 289 ms.

Takeaways:
- The ANE only takes static shapes. "Preferred neural engine" on the dynamic asset times the same as the GPU, so it falls back. fp16 with static buckets on the ANE is the fastest configuration, about 3× faster than the GPU, and should also be the most power-efficient.
- Weight compression shrinks files and memory but runs **slower** than fp16 on every compute unit in this runtime, and quantized graphs are very slow on the ANE. int8 is the best compressed choice: it is lossless in text, and its CPU speed is close to fp16.
- `cpu_only` is roughly as fast as the GPU for this model on the M4.

## Limitations, workarounds, findings

- `transformers.AutoModel(..., trust_remote_code=True)` refuses the repo because its static import check finds `pyannote`, which is imported lazily only for longform audio. The workaround: download with `huggingface_hub`, import `modeling_gigaam.py` directly, build the model with hydra and load `pytorch_model.bin`. The result is identical to AutoModel. The `gigaam` pip package pins torch ≤ 2.5.1, so it was not used.
- With `torch.export.Dim("frames", min, max)`, export fails on guards for T' == 1 from the attention reshapes. `Dim.DYNAMIC(min=16, max=4000)` works.
- The int4 per-block preset cannot block depthwise conv weights ([768, 1, 5]), so those and the CTC head use int8. pal4 skips the CTC head because 257 is not divisible by 16.
- fp16 conversion uses `coreai_opt.casting.cast_fp32_to_fp16` on the decomposed ExportedProgram, so the input and output are fp16.
- **ANE compile cost:** the first `AIModel.load` with neural-engine preference for the 5-bucket asset took about 120 s (about 15 s for a 2-bucket test). Later loads are cached and take 0–0.3 s. In the app, warm up and compile in the background, or ship fewer buckets.
- **Runtime failure, reproducible, raises and does not crash:**
  ```
  await AIModel.load("gigaam_v3_e2e_ctc_fp16_ane.aimodel")  # no specialization_options
  ```
  Then `load_function("main_s5")` raises `RuntimeError: ... Program load failed — no memory (transient; retry under lower memory pressure)` (ANE error 53). This happens on every attempt, with 50 % system memory free. The same asset loads fine with `SpecializationOptions.default()`, `.cpu_only()`, or preferred `neural_engine`/`gpu`. The dynamic assets load fine with no options. In Swift, always pass explicit specialization options for the static asset.
- **SIGTRAP crashes at 02:03–02:13:** the `Python-2026-10-05-0203*/0204*/0213*.ips` reports did not come from this tool. At that time the crashing Python processes were running from `Tools/convert/{whisper,parakeet,diarization}`. Every GigaAM runtime call exited cleanly (all worker exit codes were 0). As a precaution, `parity.py` now runs each variant in its own subprocess, makes calls strictly one at a time, and checks the input name, dtype (`float16`, contiguous), rank, and that T is in [16, 4000] or exactly the bucket length.
- 30 s clips work. The model card recommends at most 25 s per segment; for longer audio, segment with VAD.
