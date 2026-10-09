# GigaAM-v3 e2e_rnnt → Core AI

> **0.2.5:** the Core AI exporter (`.aimodel`, coreai-torch / coreai-opt) was removed; the model ships as Core ML only (`coreml/export.py`, see `../README.md`). Numbers and commands below that concern `.aimodel` are historical; scripts they name may no longer exist.

Source: `ai-sage/GigaAM-v3`, revision `e2e_rnnt`, MIT license. The encoder is the same 16-layer Conformer as e2e_ctc (d = 768, rotary attention, conv1d subsampling ×4, 40 ms frames). The CTC head is replaced by an RNN-T head:

- **Prediction network:** Embedding(1025, 320), then a 1-layer LSTM with 320 units.
- **Joint:** `enc` Linear 768→320 and `pred` Linear 320→320, then ReLU and Linear 320→1025.
- **Vocabulary:** 1024 SentencePiece pieces plus blank (id 1024).

The output is punctuated, normalized Russian text, the same as e2e_ctc.

Toolchain and front-end are the same as e2e_ctc (see `RESULTS.md`). The checkpoint's `window` and `mel_filters` are bit-identical to e2e_ctc's, and `export_rnnt.py` asserts this.

Scripts:
- `rnnt_common.py`: model loading, export wrappers, greedy decoding, CER/WER.
- `export_rnnt.py`: builds the assets and spec files.
- `parity_rnnt.py`: parity, CER/WER and timings.
- `ane_probe_rnnt.py`: Neural Engine placement probe.

## Assets (`out/e2e_rnnt/`)

| file | weights | du -sh | functions | compute unit |
|---|---|---|---|---|
| `gigaam_v3_e2e_rnnt_fp16.aimodel` | fp16 | 442M | `encoder` (dynamic T), `encoder_5s/10s/15s/20s/30s` (static), `decoder`, `joint` | `cpu_only()` |
| `gigaam_v3_e2e_rnnt_fp16_ane.aimodel` | fp16 | 424M | `encoder_5s/10s/15s/20s/30s` only | preferred Neural Engine |
| `gigaam_v3_e2e_rnnt_step_fp16.aimodel` | fp16 | 3.0M | `decoder`, `joint` only (same I/O as in `fp16`) | `cpu_only()` |
| `gigaam_v3_e2e_rnnt_int8.aimodel` (optional) | int8 per-channel (`presets.w8`), all layers | 216M | same as fp16 | `cpu_only()` |

The other files are:
- `frontend.json`, `window.f32`, `mel_filters.f32`: the e2e_ctc front-end, with buckets and I/O updated.
- `vocab.json`
- `model.json`: full I/O spec, asset usage and the decoding loop.
- `parity_rnnt_results.json`, `parity.log`, `parity_ane.log`

Weights are shared between the functions inside one asset.

**Why there are two fp16 assets:** with all the functions in one asset, a preferred-Neural-Engine load did not put the static buckets on the ANE. The 5 s bucket took 31 ms, which is CPU/GPU speed, and its numerics looked fp32-like (max|Δ| 0.02), probably the GPU fallback. An asset that contains only the buckets does run on the ANE (8.8 ms for 5 s), so the Swift app should:
- load `fp16_ane` with preferred Neural Engine, for the encoder;
- load `step_fp16` (3 MB) with `cpu_only()`, for `decoder` and `joint`;
- load `fp16` with `cpu_only()` only if you need the dynamic or static encoder as a CPU fallback;
- **never load the `fp16` asset with preferred Neural Engine.**

## I/O

| function | inputs | outputs |
|---|---|---|
| `encoder` | `features` f16 [1,64,T], T ∈ [16, 4000] | `encoded` f16 [1,320,T′] |
| `encoder_Ns` (N = 5,10,15,20,30) | `features` f16 [1,64,Tb], Tb = 499/999/1499/1999/2999; `length` int32 [1] = T valid frames | `encoded` f16 [1,320,ceil(Tb/4)] (125/250/375/500/750); use the first T′(T) frames |
| `decoder` | `token` int32 [1,1], `h` f16 [1,1,320], `c` f16 [1,1,320] | `decoder_out` f16 [1,320], `h_out`, `c_out` [1,1,320] |
| `joint` | `encoder_frame` f16 [1,320] (= `encoded[0,:,t]`), `decoder_out` f16 [1,320] | `token_logits` f16 [1,1025], unnormalized; blank = 1024 |

- T′ = ((T−1)//2+1−1)//2+1, about T/4.
- `encoded` is already multiplied by the joint's encoder linear (`head.joint.enc`), and `decoder_out` by its prediction linear (`head.joint.pred`). The joint is therefore only `Linear(relu(enc + dec))`.
- GigaAM applies `log_softmax` to the joint output. That does not change the argmax, so it is left out.

**Front-end:** the same as e2e_ctc. It is 16 kHz audio, n_fft = win = 320, hop 160, `center=false`, a bf16-rounded Hann window, 64 HTK mel bands, `ln(clamp(mel, 1e-9, 1e9))`, and no normalization.

**Static buckets are pad-masked**, so they give exactly the `encoder` result on the unpadded input. This differs from e2e_ctc's buckets, which have no mask, so their trailing padding changes the attention context. To use a bucket:
1. Compute features for the real audio only (T frames).
2. Copy them into a zero `[1,64,Tb]` buffer and pass `length=[T]`.

Inside the graph:
- Mel frames ≥ T are zeroed before the first conv, and the conv outputs past the valid length are zeroed before the second conv and after it. Each strided conv then sees zeros, like its own padding on an unpadded input.
- Padded encoder frames get a −10000 key bias in every attention layer, as GigaAM's batched `att_mask` does.
- Padded frames are zeroed before every depthwise conv (GigaAM's `pad_mask`).

The mask is an int32 compare `arange(Tb) < length`. Masks at T/2 and T/4 are strided slices of it, because frame j of a stride-2/pad-2/kernel-5 conv is valid iff input frame 2j is valid. The pad content does not matter.

On the CPU, static buckets match the dynamic encoder (112/112 identical transcripts).

**Vocabulary (`vocab.json`):**
- `pieces[0..1023]`, `blank_id` 1024, `word_boundary`/`space_marker` "▁", `special_ids` {unk: 0}. There are no byte-fallback pieces.
- To detokenize, concatenate the pieces, replace ▁ with a space and trim. This equals `sentencepiece.decode` on all 112 test clips.

**Greedy RNN-T decoding** (`model.json → decoding`, identical to `RNNTGreedyDecoding._greedy_decode`):
```
h = c = zeros[1,1,320]; (dec, h, c) = decoder(token=1024 /*blank*/, h, c)   // embedding(blank) == 0 == GigaAM's start input
for t in 0..<T′:
    symbols = 0
    while symbols < 10:                                // max_symbols_per_step = 10
        k = argmax(joint(encoded[0,:,t], dec))
        if k == blank: break                           // keep (dec, h, c), go to t+1
        emit k; (dec, h, c) = decoder(k, h, c); symbols += 1
```

## Parity (`parity_rnnt.py`)

The test set is 112 clips:
- 12 TTS clips: `Bench/data/tts/ru_*.wav`, refs from `tts_smoke_ru.jsonl`.
- The first 50 of `golos_crowd_test_1k`.
- The first 50 of `golos_farfield_test`.

Clips run from 1.1 to 27 s; each uses the smallest bucket that fits.

How the PyTorch reference was checked:
- The numpy front-end plus the fp32 export wrappers gives the same transcripts as the official pipeline (torchaudio front-end + `ConformerEncoder` + `RNNTGreedyDecoding`): 112/112 identical.
- In PyTorch, the wrapper's encoder differs from the original by 1e-5, and the padded static bucket by 1e-5.

Encoder diffs compare against the fp32 `encoded` on the valid frames. Core AI decoding is free-running greedy decoding on Core AI encoder, decoder and joint outputs.

| | encoder max\|Δ\| / mean\|Δ\| | token ids == PyTorch | CER all | WER all |
|---|---|---|---|---|
| PyTorch fp32 (official) | — | — | 6.79 % | 9.44 % |
| fp16 `encoder` (dynamic), CPU | 0.256 / 0.0112 | **112/112** | 6.79 % | 9.44 % |
| fp16 `encoder_Ns` (static), CPU | 0.241 / 0.0112 | **112/112** | 6.79 % | 9.44 % |
| fp16_ane `encoder_Ns`, **ANE** | 1.72 / 0.101 | 108/112 | 5.13 % | 8.05 % |
| int8 dynamic, CPU | 1.43 / 0.037 | 108/112 | 6.84 % | 9.75 % |
| int8 static, CPU | 1.48 / 0.037 | 109/112 | 6.77 % | 9.44 % |

Decoder and joint, fp16 on CPU:
- **Teacher-forced along the PyTorch path** (Core AI encoder frames, decoder and joint): joint argmax agreement 12140/12148 = **99.93 %**. `decoder_out` max|Δ| is 0.149.
- **Isolated, on identical PyTorch inputs:**
  - `decoder_out` max|Δ| 0.110 and h/c 0.068 over 200 steps;
  - `joint` logits max|Δ| 0.89, argmax 479/480 (one near-tie).
- **int8:** teacher-forced agreement is 99.52 %, and isolated joint argmax is 480/480.

ANE differences: the ANE runs everything in fp16, so the encoder error is about 10× larger than on the CPU. All 4 changed transcripts are benign or better:
- "Makoes" → "Macos"
- "+9 809 725 750" → the number spelled out, which matches the golos reference. This one clip causes most of the crowd CER drop.
- "НСТВ" → "НТВ"
- "Глоблака поля" → "Облака поля"

### CER / WER by set (lowercase, punctuation stripped, ё→е)

| | tts_ru (12) | golos_crowd (50) | golos_farfield (50) | all (112) |
|---|---|---|---|---|
| PyTorch e2e_rnnt fp32 | 5.16 / 7.14 | 9.73 / 12.89 | 4.02 / 6.48 | 6.79 / 9.44 |
| Core AI e2e_rnnt fp16 (CPU, dynamic or static) | 5.16 / 7.14 | 9.73 / 12.89 | 4.02 / 6.48 | 6.79 / 9.44 |
| Core AI e2e_rnnt fp16_ane (ANE encoder + CPU decoder/joint) | 4.87 / 6.25 | 6.22 / 10.10 | 3.95 / 6.48 | 5.13 / 8.05 |
| Core AI e2e_rnnt int8 (CPU, dynamic) | 5.16 / 7.14 | 9.78 / 13.24 | 4.08 / 6.88 | 6.84 / 9.75 |
| *PyTorch e2e_ctc fp32 (for comparison)* | 4.57 / 6.25 | 11.48 / 14.98 | 3.95 / 6.07 | 7.46 / 10.06 |

All values are CER % / WER %.

Golos refs are lowercase and spell numbers out, so the normalized e2e output ("15", "1 кг", "+9 809…") is penalized the same way for both models.

**RNN-T vs CTC per clip:** RNN-T is better on 8 clips and worse on 11. The big wins are the CTC artifacts that RNN-T removes:
- "трансляциюAПЛe Manchestr и Norвиiчh" → "трансляцию АПЛ Манчестер и Норвич" (17 → 0 char errors)
- "Лoвe" → "Лав"
- "Epica" → "Эпика"
- "собакам" → "собаку"

RNN-T's losses are small: "побыть" for "побывать", "2 часа" for "два часа", "смотрёшках", "диктатору".

### `step_fp16` asset (`verify_step_rnnt.py`)

This is a follow-up: a separate 3 MB asset holding only `decoder` and `joint`, so the app no longer needs the 442 MB `fp16` asset for them. One child process loaded the step asset and the fp16 asset with `cpu_only()`, and `fp16_ane` with preferred Neural Engine (cached, 3 s).

- **Descriptors:** identical to the fp16 asset's `decoder`/`joint`, with the same names, dtypes and shapes.
- **Identical inputs along the decode paths of the 12 TTS clips:** `decoder_out`, `h`, `c` and joint logits are bit-identical (max|Δ| 0), and joint argmax agrees on 1523/1523.
- **Greedy tokens with the fp16_ane encoder on the ANE:** the step asset matches the fp16 asset on 12/12. The text matches PyTorch fp32 on 11/12; the 12th is the known benign ANE change "Makoes" → "Macos".
- **CPU timing:** `decoder` 0.22 ms and `joint` 0.17 ms per call.

## Timings (Apple M4, median of 20 calls after 3 warm-ups, model call only)

The machine was shared with other jobs. The clips are TTS audio concatenated to exactly fill each bucket.

| encoder | 5 s | 10 s | 15 s | 20 s | 30 s |
|---|---|---|---|---|---|
| fp16_ane static, **ANE** | **8.8 ms** | **13.9** | **27.1** | **40.4** | **71.9** |
| fp16 static, CPU | 28.5 | 56.1 | 85.7 | 114.6 | 181.9 |
| fp16 dynamic, CPU | 28.5 | 58.5 | 96.7 | 130.5 | 245.1 |
| int8 static, CPU | 31.1 | 58.5 | 87.7 | 120.0 | 198.1 |
| int8 dynamic, CPU | 31.2 | 61.8 | 98.3 | 138.0 | 244.2 |
| fp16 multi-function asset, preferred ANE (not on ANE, do not use) | 31.0 | 61.5 | 83.9 | 102.5 | 166.2 |
| PyTorch fp32 eager CPU | ~210 | | ~300 | | |

Decoder and joint (fp16, CPU, Python call overhead included; int8 is the same):
- `decoder` takes **0.19 ms** per call and `joint` **0.14 ms** per call.
- The greedy loop over a 5 s clip (125 frames, 30 tokens) takes 26 ms.
- For 15 s (375 frames, 86 tokens) it takes 75 ms.
- The loop costs about (T′ + tokens) joint calls plus `tokens` decoder calls. In Swift, without per-call Python/NDArray overhead, it should be cheaper. The next optimisation would be batching the joint over frames.

Load and compile times:
- fp16_ane first load (5 buckets, ANE compile): 91 s, cached afterwards.
- fp16 `cpu_only` load: 5–17 s first time.

## Swift greedy decoder and contextual biasing (`out/e2e_rnnt_fused/`)

`export_rnnt_weights.py` writes `rnnt_step_weights.{f16,json}` (3.2 MB: joint, embedding, LSTM and the prediction linear, in the asset's fp16 values) and `vocab_scores.json` (SentencePiece unigram scores). No new Core AI asset.

`GigaAMRNNTEngine.decodeMode`: `coreai` = one Core AI `joint` call per step and one `decoder` call per token (the old path); `hybrid` (default when the weights are present) = joint in Swift (`RNNTStepMath`, Accelerate sgemv), LSTM step in Core AI; `swift` = both in Swift. Near-ties (top-2 margin < 0.25) are re-scored by the Core AI `joint`. The Swift and Core AI logits differ by up to ~1 (median 0.3, fp16 math in the asset), but every argmax disagreement on the 3 × 100 RU sets had a margin < 0.02, so `hybrid` gives the same tokens. Batching frames into one sgemm (`jointBlock` > 1) was slower: emissions every ~3 frames cut the blocks.

Decode time per utterance, p50 ms (M4, `soroka-bench asr`, other jobs running; the encoder is unchanged):

| set | coreai | hybrid | swift | identical to coreai (hybrid / swift) |
|---|---|---|---|---|
| FLEURS-ru 100 | 11.0 | 2.7 | 3.4 | 100/100 / 99/100 |
| Golos crowd 100 | 4.0 | 0.95 | 1.07 | 100/100 / 100/100 |
| Golos farfield 100 | 3.1 | 0.81 | 0.70 | 100/100 / 100/100 |

Share of decoding in the segment time on FLEURS: ~27% → ~7%. The fp32 LSTM in `swift` mode drifts from the fp16 asset (up to 0.4 per step on h/c) and changed one FLEURS transcript (a full stop), so it is not the default.

**Contextual biasing** (`setBiasPhrases(_:weight:)`, `soroka-bench asr --bias <file> --bias-weight 3`) uses an Aho–Corasick phrase tree over the phrases' tokens (Viterbi segmentation with `vocab_scores.json`). Phrase continuations get +weight, and breaking a partial match takes the partial bonus back. A stem (the phrase minus 2 trailing characters) is banked and the ending is left to the model, because Russian inflects names: "Шпаковскому", not "Шпаковский". The blank decision is the model's, except inside a partial match, where a boosted continuation may beat blank. Phrases are boosted as given and capitalized. Lowercase variants cost +0.3 pp WER on FLEURS (common first pieces like "▁пост"), so they are not added. A bare "▁" first piece is never boosted.

Test set: `Bench/scripts/make_bias_set.py`, 84 TTS sentences (Milena) with 42 rare names, places, brands, IT terms and drugs; the bias list is `Bench/manifests/bias_terms_ru.txt`. Scores are from `Bench/scripts/score_bias.py`.

| | term recall | WER bias set | WER FLEURS-ru 100 (unrelated list) | WER Golos crowd 100 (unrelated list) |
|---|---|---|---|---|
| no biasing | 58.3% | 12.08 | 4.95 | 11.09 |
| weight 2 | 67.9% | 10.59 | 4.90 | 11.09 |
| **weight 3** (default) | **71.4%** | **10.59** | 5.00 | 11.09 |
| weight 4 | 69.0% | 11.65 | — | — |

(The WER here is `score_bias.py`'s normalization, not the duel's; compare only within a column.) The remaining misses:
- deletions: Мкртчян, Джира, Гитлаб;
- Latin output: Wildberries;
- spellings the model does not produce from TTS audio: Тираферм, Празел.

For words the model only writes another way, use `SorokaText.ReplacementMap` ("ютуб → YouTube").

## ANE probe (`ane_probe_rnnt.py`, out/e2e_rnnt/probe/)

Each probe is a single-function `encoder_5s` asset, loaded once per unit. Diffs are against fp32 on a 3.5 s clip padded to 5 s.

| probe | CPU ms | ANE ms | ANE max\|Δ\| / mean |
|---|---|---|---|
| no mask (like e2e_ctc) | 37.1 | 8.4 | 5.79 / 0.29 (padding changes the result) |
| `length` int32, int32 compare + strided masks (**shipped**) | 38.8 | 9.0 | 1.43 / 0.126 |
| `valid` f16 mask input | 38.1 | 9.0 | 1.43 / 0.126 |

All three probes run on the ANE. The int32 `length` input does not block ANE placement, so the shipped I/O is identical to Parakeet's static buckets.

The first export computed the mask with fp16 `arange`/`floor` (superseded). It was replaced because fp16 cannot represent frame indices above 2048 exactly, which matters for buckets of 20 s and longer. It was never tried on the ANE on its own, only inside the multi-function asset.

## Crashes, runtime failures, rule compliance

- **No Core AI crash in any of my runs.** Every worker exited 0, and every runtime call ran in a child process with inputs validated against the descriptor (names, dtype, rank, static dims, T range).
- Four `Python-2026-10-05-1257*/1258*.ips` reports (SIGSEGV in `libBNNS BNNSGraphCompileMLIR`, Python 3.13) were written at 12:57:05–12:58:34. That was before my first Core AI runtime call (12:59), from short-lived processes I did not start. No reports were written after 12:58:34.
- **Preferred-Neural-Engine loads, one per asset:**
  - `fp16` multi-function, floor-mask build (superseded): did not run on the ANE.
  - `fp16` multi-function, final build: did not run on the ANE.
  - `int8` multi-function: did not run on the ANE. This one was **an accidental ANE try of an int8 asset**; it completed without a crash.
  - The three probes, and `fp16_ane`: ran on the ANE.
- **GPU-path risk:** the "not on ANE" loads probably fell back to the GPU (MPSGraph) path, given their latency and fp32-like numerics. They did not crash, but they are why the app must not load the multi-function asset with ANE preference.
- No `default` or GPU specialization was requested. Decoder and joint always run on `cpu_only()`.
- **Rule 4:** there is no batched matmul with inner dim 1 (the LSTM gate linears have K = 320, the attention matmuls K = 48 or T′) and no `rsqrt` normalisation. Masks are multiplies and additive biases, and the decoder is an explicit LSTM cell.

## Leftovers

Nothing was deleted (rm is refused):
- `out/e2e_rnnt/probe/`: 1.2 GB. Three probe assets plus `feats.npy`/`ref.npy`, safe to delete.
- `out/e2e_rnnt/superseded/`: 427 MB. The first fp16 asset with the fp16 floor mask, its logs and its ANE result JSON, safe to delete.
- `Tools/convert/.cache/parity_rnnt/`: 161 MB of job/result pickles.
- `Tools/convert/.cache/hf`: the downloaded `e2e_rnnt` revision.
- `~/Library/Caches/coreai-cache` grew from about 49 GB to 64 GB during this work: CPU and ANE specializations of the 3 assets and 3 probes, plus other jobs running at the same time. Disk free is now about 48 GB.
