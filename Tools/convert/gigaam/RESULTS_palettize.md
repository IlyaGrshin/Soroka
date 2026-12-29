# GigaAM-v3 e2e_rnnt: weight palettization for the Neural Engine

> **0.2.5:** the Core AI exporter (`.aimodel`, coreai-torch / coreai-opt) was removed; the model ships as Core ML only (`coreml/export.py`, see `../README.md`). Numbers and commands below that concern `.aimodel` are historical; scripts they name may no longer exist.

Goal: shrink the ANE encoder asset (`gigaam_v3_e2e_rnnt_fp16_ane.aimodel`, 423 MB, static buckets 5/10/15/20/30 s)
without losing WER or ANE speed. Activations stay fp16; shapes stay static; only the weights are stored as k-means
look-up tables (LUT). Script: `palettize_rnnt.py`. Apple M4, macOS 27.0 (26A428), coreai-opt 0.3.0, coreai-torch 0.4.3.

## TL;DR

- **`pal6` (6-bit LUT, per-grouped-channel, group 16) is a drop-in replacement:** 423 → **162 MB** (−62 %),
  runs on the ANE, **faster** (5 s bucket 8.5 → 6.3 ms; 15 s 26.2 → 24.7 ms), WER within ±0.1 pp on all three
  full RU sets. Recommended.
- `pal4mix` (4-bit g16, sensitive layers 6-bit) is 115 MB and as fast, but loses 0.28 pp on the farfield
  plain subset → fails the 0.2 pp acceptance bar; keep as an option for a "lite" pack.
- **How you palettize matters on the M4 ANE.** The LUT must be applied *after* conversion
  (`coreai_opt.coreai_utils.palettize_weights` on the Core AI program). Torch-level `KMeansPalettizer`
  (presets `w6`/`w8`) produces assets that **abort the process on the first ANE inference**
  (`ANERegion.mm:414 … Code=-19`), the same crash as the int4 Whisper repro.

## ANE re-check after the forced reboot (2026-10-06) → `pal6_v2`

Symptom: the shipped pal6 asset's 10–30 s buckets returned garbage on the ANE (empty text), 5 s and every bucket on
the CPU were correct; the app routed > 5 s to a CPU runner (`GigaAMRNNTEngine.aneMaxFrames` = 499).

| check (FLEURS-ru clip, ANE vs CPU of the same asset, per-frame corr over valid frames) | result |
|---|---|
| shipped v1 asset, offline compile | all 5 buckets get an ANE region (no GPU fallback in the package) |
| shipped v1 asset, `encoder_10s`, loaded from the warm ANE compiler cache | **corr mean 0.34, min −0.02** (garbage) |
| same graph rebuilt from the same code (16 layers, `encoder_5s,encoder_10s`), fresh ANE compile | corr min **0.993** (OK, but the Parakeet LUT-behind-`transpose` signature) |
| 2 layers, linears as 1×1 convs, blocked attention, `encoder_30s` (22 s of speech) | corr min **0.9995**, mean 0.9999 |

1. The garbage is not in the graph: a freshly compiled program of the same graph is correct. The ANE programs of the
   long buckets that the system had cached (compiled around the machine-wide ANE hang / forced reboot) are bad and
   survive a coreai-cache purge (that cache is not the ANE compiler's). Any new asset (new program hashes) avoids
   them; `pal6_v2` is one.
2. Same patterns as Parakeet: palettized `nn.Linear` weights sit behind a `transpose` (corr 0.993 vs CPU) →
   `pal6_v2` turns every encoder linear (+ the joint's encoder projection) into a 1×1 conv (`probe_buckets.LinearConv`).
   GigaAM's subsampling already runs time-last (`[1, C, T]` conv1d), so no layout fix is needed; it has rotary (not
   Transformer-XL) attention, so no relative shift.
3. Attention runs queries in row blocks of ≤ 16·375² scores for the 20/30 s buckets (`rnnt_common.ATT_MAX_SCORES`;
   exact, 5–15 s unchanged). Note: it was added while bisecting on a misread region listing (the ANE regions are
   nested in `binary_0.llir.bundle/<first>/h16g/*.mlir.bc`); the v1 graph also compiles every bucket, so the blocks
   are a precaution (smaller ANE tiles), not a proven fix.
4. `pal6_v2`: 177 MB (v1 162 MB). Build: `palettize_rnnt.py build pal6_v2` → `out/e2e_rnnt_pal6_v2/`.
   Probes: `probe_buckets.py build|feats` + `soroka-bench runner-load --features --dump` + `parakeet/ane_compare.py diff`.

## Variants and results

Latency = `palettize_rnnt.py probe` (one ANE load per process, median of 20 calls after 3 warm-ups, model call
only, real speech padded into the bucket), median of 3 alternating runs, load average 1.6–1.8.
`CPU ms/call` (process CPU time per call) stays ~0.5 ms for every ANE variant, i.e. no CPU fallback.
WER = `soroka-bench asr --engine gigaam-rnnt --compute ane` on the full sets, scored with `score.py`;
"plain" = items where no hypothesis of the three runs below contains digits/Latin (same rule as
`summarize_duel.py`, but the subset is computed over these three runs, so absolute plain values differ from
the 2026-10-05 multi-engine table: fp16 FLEURS plain here 3.31 vs 2.68 there).

| variant | asset | ANE 5 s | ANE 15 s | FLEURS-ru WER / plain | Golos crowd WER / plain | Golos farfield WER / plain |
|---|---|---|---|---|---|---|
| fp16_ane (baseline) | 423 MB | 8.48 ms | 26.12 ms | 4.41 / 3.31 | 9.83 / 4.21 | 5.79 / 4.79 |
| **pal6** (6-bit g16) | **162 MB** | **6.29** | **24.69** | 4.41 / 3.22 | 9.79 / 4.08 | 5.88 / 4.86 |
| pal4mix (4-bit g16 + 6-bit sensitive) | 115 MB | 6.29 | 24.48 | 4.41 / 3.22 | 9.47 / 4.16 | 5.91 / **5.07** |
| pal4g (4-bit g16 everywhere) | 108 MB | 6.34 | 24.58 | (100-item subsets only, see below) | | |
| tpal6 / tpal8 (torch-level KMeansPalettizer w6 / w8) | 162 / 213 MB | **abort** on 1st ANE inference | | – | | |

Δ vs fp16 (pp, full sets): pal6 0.00 / −0.04 / +0.09 overall, −0.09 / −0.13 / +0.07 plain → **pass**.
pal4mix 0.00 / −0.36 / +0.12 overall, −0.09 / −0.05 / **+0.28** plain → fails on farfield plain.

Bench encoder latency (`asr.encoder_ms` P50 over the set, machine shared with other agents, so indicative):
FLEURS 24.9 (pal6) / 24.9 (pal4mix) vs 26.7 ms (fp16); crowd 8.4 / 6.7 vs 9.2; farfield 6.9 / 6.4 vs 10.3.

100-item subsets (`*_100.jsonl`), WER: fp16 4.95 / 11.09 / 6.09, pal6 4.95 / 10.90 / 6.09,
pal4mix 5.11 / 11.85 / 5.39, pal4g 5.26 / 12.05 / 5.85 (FLEURS / crowd / farfield). pal4g was not run on the
full sets: it is worse than pal4mix on the subsets and only 7 MB smaller.

Encoder numerics vs PyTorch fp32 on the probe clips (mean|Δ| 5 s / 15 s): fp16_ane 0.126 / 0.106,
pal6 0.155 / 0.129, pal4mix 0.396 / 0.322, pal4g 0.487 / 0.420.

First ANE load (compile, then cached): pal4mix / pal4g 53 s, fp16 ~90 s (RESULTS_rnnt.md). Offline
`coreai-build compile --architecture h16g --preferred-compute neural-engine`: fp16 → 429 MB `.aimodelc`,
pal6 → 192 MB (the LUT stays compressed in the compiled model, weights are still shared by the 5 functions).

## Fallbacks (if a LUT asset ever does not get the ANE)

- CPU (`cpu_only`) runs the pal6 asset correctly but slower than fp16: 38 / 102 ms (5 / 15 s bucket, measured
  while a k-means build was running) vs fp16 CPU 28.5 / 85.7 ms (RESULTS_rnnt.md).
- Decompress-at-install (ship 162 MB, expand LUT → fp16 asset on device) would keep today's fp16 speed, but is not
  needed: the post-conversion LUT asset already runs on the ANE and faster than fp16.
- GPU was not exercised (rule: no GPU in Python converter processes).

## Why torch-level palettization fails on the ANE (and post-conversion works)

- `KMeansPalettizer` (`presets.w6()`, `presets.w8()`) writes the LUT into the torch graph. After export the
  `lut_to_dense` result goes through `reshape`/`transpose` before the conv/matmul. The ANE compiler for h16g
  reports `ane_validation_message("Unsupported mps.dequantize_lut op for this ANE architecture")` → `ANE I/O op can
  only do F16 MemRef <-> F32 Tensor cast`.
  - w6 grouped: the compiled model is **2.2 GB** (dequantized per function, 5 × the dense weights).
  - w8 per-tensor: compiled 216 MB, same validation message.
  - At run time both abort Python on the first inference: `ANERegion.mm:414: failed assertion 'ANE inference
    operation failed … Code=-19'` (one attempt each, crash-isolated subprocess).
- `palettize_weights` on the converted program rewrites each weight constant in place (LUT feeds
  `conv2d`/`batch_matmul` directly). Offline compile of a 5 s function with each format (no inference):
  pal8 per-tensor, pal4 per-tensor, pal6 g16, int8 per-channel and fp8-e4m3 per-channel all compile with only
  the validation note that fp16 also gets (the int32 `length` mask); a LUT stored as int8 (`lut_dtype=INT8`) is
  rejected (`Dequant layer must have int8, uint8, int4, e4m3 or mx input format`).
- This contradicts the old rule "compressed weights are slower on ANE": that was linear int4/int8 and
  torch-level pal4 (e2e_ctc). Post-conversion LUT weights are *faster* than fp16 on the ANE here (less weight
  traffic).

## Reproduce

```sh
cd Tools/convert
.venv/bin/python gigaam/palettize_rnnt.py build pal6      # ~12 min (k-means once per function); -> out/e2e_rnnt_pal6/
.venv/bin/python gigaam/palettize_rnnt.py ref             # fp32 reference clips for probe (once)
.venv/bin/python gigaam/palettize_rnnt.py probe gigaam/out/e2e_rnnt_pal6   # own process; ANE latency + diff
cd ../.. && Packages/SorokaKit/.build/release/soroka-bench asr --engine gigaam-rnnt \
  --model Tools/convert/gigaam/out/e2e_rnnt_pal6 --compute ane --manifest Bench/manifests/fleurs_ru_test.jsonl
```

The core of the export (after `TorchConverter(...).to_coreai()` of the five `encoder_<N>s` functions, exactly as
`export_rnnt.py --variants fp16_ane`):

```python
from coreai_opt.coreai_utils import CompressionGranularity, palettize_weights
program = palettize_weights(program, None, n_bits=6,
                            granularity=CompressionGranularity.PER_GROUPED_CHANNEL, group_size=16)
```

The variant directory holds the encoder under the name the engine expects (`gigaam_v3_e2e_rnnt_fp16_ane.aimodel`)
plus relative symlinks to `frontend.json`, `window.f32`, `mel_filters.f32`, `vocab.json`, `model.json` and
`gigaam_v3_e2e_rnnt_step_fp16.aimodel` in `out/e2e_rnnt/`. To ship it, copy the 162 MB asset over (or next to)
the fp16_ane asset; I/O is identical. Note the engine labels it `fp16_ane` (the label comes from the file name).

## Files

| path | size | notes |
|---|---|---|
| `out/e2e_rnnt_pal6/` | 162 MB | **recommended** |
| `out/e2e_rnnt_pal4mix/` | 115 MB | 4-bit, fails farfield plain by 0.08 pp over the bar |
| `out/e2e_rnnt_pal4g/` | 108 MB | 4-bit everywhere, subsets only |
| `out/e2e_rnnt_tpal6/`, `out/e2e_rnnt_tpal8/` | 162 + 213 MB | torch-level, abort on ANE: keep only as repro, safe to delete |
| `out/e2e_rnnt_pal_ref/` | 1 MB | fp32 reference clips for `probe` |
| `out/palettize_logs/` | <1 MB | build/probe logs |
| `Bench/results/palettize/` | 5 MB | bench runs (subsets, full sets) |

## Rule compliance / crashes

- Every build, compile and first load ran in its own process; CPU / ANE only (no GPU or default specialization);
  no `.persistent` cache policy; `coreai-build compile` always with `--architecture h16g`.
- Crashes: 2, both expected-risk single attempts — `tpal6` and `tpal8` first ANE inference (`ANERegion.mm:414`).
  No retries of a crashed config.
- One mistake: the offline sweep script had no `__main__` guard, so the k-means worker processes (spawn) re-ran it
  and started duplicate offline compiles in parallel (no inference, no crash besides one aborted duplicate
  `coreai-build`); the main-process results are the ones reported.
