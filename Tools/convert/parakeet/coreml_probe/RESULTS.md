# Probe: Parakeet Unified EN v3 → Core ML on the Neural Engine (macOS 26 question, 2026-10-08)

Question: can the shipped Parakeet assets (`parakeet_unified_en_ane_pal6.aimodel`: offline buckets 5/15/30 s + the
560 ms streaming window over one 6-bit weight set, 561 MB; `parakeet_unified_en_step_fp16.aimodel`: decoder + joint,
16 MB, CPU; RESULTS_split.md «v3») run through Core ML (macOS 15 opset) on the ANE with the same size, speed and WER?
Earlier probes: `../../gigaam/coreml_probe/RESULTS.md` (GigaAM, same recipe), `../../nemotron_diar/coreml_probe/` (removed, last in tag `v0.2.15`).

```sh
uv run export.py enc --fns encoder_stream_560ms encoder_30s --layers 1 --variants fp16 pal6   # 1-layer probes (ANE 0.5–1.3 s)
uv run export.py enc --variants pal6 --multi          # 4 functions, one weight set -> out/ane_pal6_24l_multi.mlpackage
uv run export.py step                                 # decoder + joint fp16 -> out/step_fp16.mlpackage
swiftc -O bench.swift -o out/bench
python3 watchdog.py 300 out/bench out/ane_pal6_24l_multi.mlmodelc ne 300 --function encoder_stream_560ms   # one compile per process
python3 watchdog.py 1500 .venv/bin/python asr.py coreml out/ane_pal6_24l_multi.mlmodelc out/step_fp16.mlmodelc --mode offline|stream \
    [--manifest ../../../../Bench/manifests/<set>.jsonl] --tag <tag>
(cd ../../../../Bench && .venv/bin/python scripts/score.py ../Tools/convert/parakeet/coreml_probe/out/asr/<tag>/)
python3 ../../gigaam/coreml_probe/coldload.py $PWD/out/ane_pal6_24l_multi.mlmodelc encoder_stream_560ms,encoder_5s,encoder_15s,encoder_30s
```

Toolchain: coremltools 9.0, torch 2.13.0, kmeans1d, scikit-learn 1.9.1, Python 3.13, macOS 27.0 (26A428), M4.
**Not run on macOS 26.**

## Graph and conversion

- **Same graph as v3** (`../split.py build ane …`, all the Core AI ANE fixes): encoder linears and the joint's
  encoder projection as 1×1 convs, time-last subsampling (`SUB_LAYOUT = "ft"`), the relative shift in row blocks,
  the streaming window's chunk mask as a constant, `length` as fp16. IO = the Core AI functions:
  `encoder_5s/15s/30s` (features fp16 [1, 128, 500/1500/3000], length fp16 [1] → encoded fp16 [1, 640, T']) and
  `encoder_stream_560ms` (features [1, 128, 616] = the [left 70 | chunk 2 | right 5] window → [1, 640, 77]).
- **No encoder cache state.** Like the Core AI asset (`model.json` "states": none) the streaming window recomputes its
  5.6 s left context on every hop; the only recurrent state is the decoder LSTM (h, c [2, 1, 640]), explicit input
  and output of `decoder`. So Core ML `StateType` (fp16-only) is not needed; nothing changes for the app's stream loop.
- **Trace shims** (`torch.jit.trace` sees `x.shape[1]` as a traced value): `rel_shift(bd, int(t))` (otherwise the
  flat [T·(2T−1)] path, which fails the ANE compiler from the 15 s bucket on), `torch._check` on a tensor is skipped,
  and the numpy 2 `aten::Int` converter fix from the GigaAM probe.
- **pal6:** `palettize_weights` after conversion (k-means 6 bit, per_grouped_channel g16, threshold 1024) only on
  constants that feed a `conv` (= what coreai_opt palettizes; skips the positional table and the constant chunk
  mask). 295 LUT weights. coreai_opt's fast k-means rounded weights with |w| > 6.55 to inf and kept 11 FF/pointwise
  matrices fp16; coremltools' k-means palettizes them too, so the Core ML asset is smaller and its LUTs differ.
  K-means memoized on disk (`kmeans_memo.py`): 42 min for the first function (CPU shared with another export), 30 s
  for each further one.
- **Sizes:** multifunction encoder **469.7 MB** (one bucket alone 463 MB, so the weights are shared) + step
  **16.6 MB** = **486 MB** (Core AI v3: 561 + 16 = 576 MB).

## Results

### Placement and latency

`MLComputePlan` with `cpuAndNeuralEngine`: **every compute op on the ANE** in all four functions (stream 1781,
5 s 1780, 15 s 2140, 30 s 3148 ops; + 295 `constexpr_lut_to_dense` folded at load). Unlike GigaAM, even the
`length` mask math runs on the ANE (fp16 `length`). The step (`cpuOnly`): 43 + 3 ops on the CPU.

| function | Core ML Swift (`bench.swift`) P50 / P95 ms | Core ML in the Python pipeline, P50 / P95 | Core AI v3 (RESULTS_split.md, Swift, other day) |
|---|---|---|---|
| `encoder_stream_560ms` (one hop = 160 ms) | **11.7 / 11.9** | 12.1 / 12.8 (5718 hops) | 13–17 / 14–31 |
| `encoder_5s` | **8.3 / 8.4** | 8.6 | offline P50 25 / P95 58 over all buckets; v1 ≤ 15 s P50 25, 30 s max 186 |
| `encoder_15s` | **25.9 / 26.2** | 26.7 / 31.5 | |
| `encoder_30s` | **55.2 / 55.9** | 56.1 / 56.3 | |
| `decoder` / `joint` (CPU) | 0.11 / 0.024 | – | 5 ms warm (whole step JIT) |

Load average 2.1–3.3. The Core AI v3 asset was not loaded here: its Python specialization cache is cold, and its
first ANE compile once ran 22–24 min and wedged the ANE (Bench/README.md); the Core AI numbers are the 2026-10-06
Swift runs.

### WER (Python pipeline = ParakeetEngine's algorithm: per-window front end, static buckets / 560 ms windows, greedy RNN-T with the model's own decoder/joint)

Core AI = `Bench/results/parakeet_v3_1006` (soroka-bench, Swift app pipeline, same asset generation).

| set (100 clips) | offline Core AI → **Core ML** | streaming 560 ms Core AI → **Core ML** | identical transcripts offline / stream |
|---|---|---|---|
| FLEURS-en | 4.13 → **4.13** | 5.94 → **6.08** | 95 / 86 of 100 |
| LibriSpeech clean | 1.35 → **1.41** (97 clips ≤ 30 s) | 2.26 → **2.26** | |
| LibriSpeech other | 3.35 → **3.41** | 4.22 → **4.15** | |

- Offline LS clean has 3 clips longer than 30 s; this probe truncates at 30 s (the app splits long audio), so they
  are excluded from both columns (with them Core ML shows 2.41 because of the missing tails).
- The differences are a few words per set either way (fp16 numerics + different LUTs), the same size as Core AI's own
  fp16 → pal6 deltas (RESULTS_split.md).
- ANE vs CPU of the same Core ML asset (20 FLEURS clips): encoder per-frame cosine mean 0.99992 / min 0.998 offline,
  0.99989 / 0.997 streaming (incl. the padded ramp-up and final hops); 18/20 transcripts identical in both modes. The
  1-layer streaming probe on padded windows: cosine min 0.9999 (the `[1,C,T,F]` mask bug of Core AI v2 does not
  appear with the time-last layout).

### Cold compile (fresh process name, one process loads all four functions one after another)

| | Core ML | Core AI (METRICS §4 / RESULTS_split.md) |
|---|---|---|
| first load, 4 functions | **71.5 s** (stream 15.7, 5 s 14.7, 15 s 17.2, 30 s 23.8 s); stream alone 15.9 s | 75 s (AOT, ANE compiler warm); 18.4 s JIT stream only; once 22–24 min (ANELargeModelCompilerService) |
| warm load | 0.28 s per function | stream 0.35 s, buckets 20–40 ms |
| disk cache | ~450 MB per function in `~/Library/Caches/<name>/com.apple.e5rt.e5bundlecache` (du; weights per function) | one shared `.aimodelc` 653 MB |

Every compile finished in 14–24 s, ANECompilerService only; no ANELargeModelCompilerService runs, no stalls.

## Verdict for Parakeet

**Go.** Core ML runs the whole v3 graph (offline buckets and the 560 ms window) on the ANE with no extra work for the
"streaming state" (there is none besides the decoder's h/c), is smaller (486 vs 576 MB), as fast or faster (hop
11.7 ms vs 13–17), and has the same WER within a few words. First compile ~16 s for the stream, 72 s for all four
functions, without the multi-minute ANELargeModelCompilerService runs seen with Core AI.

Open for production: the disk cache per function (~1.8 GB for four functions under the app's bundle ID; check whether
those are APFS clones); match Core AI's 11 fp16 matrices if needed; full test sets through the Swift pipeline with a
Core ML runner; M1–M3 and a real macOS 26.
