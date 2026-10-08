# Probe: GigaAM v3 e2e_rnnt encoder → Core ML on the Neural Engine (macOS 26 question, 2026-10-08)

Question: does Core ML on macOS 26 run the shipped GigaAM encoder (pal6_v2, ~170 MB, static buckets) on the ANE at Core
AI speed and quality? GigaAM is the model that decides it. The Smart Turn probe (`../../smart_turn/coreml_probe/RESULTS.md`)
had already shown Core ML putting a small fp16 transformer fully on the ANE.

```sh
uv run export.py --buckets 5 --layers 2                    # 2-layer probe first (ANE compile 0.6–1.1 s)
uv run export.py --buckets 5                               # 16 layers, fp16 + pal6 (pal6 k-means ~11 min)
uv run export.py --buckets 5 10 15 20 30 --variants pal6 --multi   # all buckets; k-means memoized → +15 s per bucket
swiftc -O bench.swift -o out/bench
INPUT_features=out/in_5s_features.f16 INPUT_length=out/in_5s_length.i32 \
  python3 watchdog.py 200 out/bench out/enc_pal6_16l_5s.mlmodelc ne 500     # placement + latency, one compile per process
uv run encode.py torch --tag torch_fp32                    # PyTorch fp32 reference encoder outputs (FLEURS-ru 100)
python3 watchdog.py 300 .venv/bin/python encode.py coreml out/enc_pal6_16l_multi.mlmodelc --unit ne --tag coreml_pal6multi_ne
python3 watchdog.py 300 ../../.venv/bin/python encode.py coreai ../out/e2e_rnnt_pal6_v2/gigaam_v3_e2e_rnnt_fp16_ane.aimodel --unit ane --tag coreai_pal6v2_ane
uv run decode.py coreml_pal6multi_ne coreai_pal6v2_ane --ref torch_fp32   # same PyTorch greedy decoder for every encoder
(cd ../../../../Bench && .venv/bin/python scripts/score.py ../Tools/convert/gigaam/coreml_probe/out/asr/<tag>/)
```

Toolchain: coremltools 9.0, torch 2.13.0, kmeans1d, scikit-learn 1.9.1, Python 3.13, macOS 27.0 (26A428), M4.
Target `ct.target.macOS15` (iOS 18 opset: `constexpr_lut_to_dense` with per-grouped-channel LUTs). **Not run on an
actual macOS 26 machine.**

## Graph and conversion

- **Same graph as `pal6_v2`:** `rnnt_common.Encoder` (pad-masked static bucket, int32 `length`, masks over the time
  axis) with every encoder `nn.Linear` and the joint's encoder projection as a 1×1 conv (`probe_buckets.LinearConv`).
  IO matches the Core AI `encoder_<N>s` function: `features` fp16 [1, 64, T], `length` int32 [1] → `encoded` fp16
  [1, 320, T'].
- **Attention blocks (fixed in the follow-up below):** `torch.jit.trace` sees `x.shape[1]` as a traced value, not a
  Python int, so the first export skipped the 20/30 s query-block split of the attention (`ATT_MAX_SCORES`) and used
  the full [1, 16, T, T] attention there. `export.py` now bakes the bucket's static T' in (`_attention_static`), so
  the graph has the blocks of the Core AI asset (20 s: 2, 30 s: 5). `--no-blocks` reproduces the first export.
- **Shim:** coremltools 9.0 folds `aten::Int` on a constant with `int(x.val)`, and numpy 2.x rejects a shape-(1,)
  array there. `export.py` re-registers the converter to use `.item()` (8 lines). No other shims were needed.
- **pal6:** `palettize_weights(kmeans, nbits=6, per_grouped_channel, group_size=16, weight_threshold=1024)` after
  conversion, on fp16 weights. These are the settings of `palettize_rnnt.py`. The clustering code is the same as
  coreai_opt's: kmeans1d for blocks with ≥ 10 k fp16 values, otherwise sklearn `KMeans(random_state=0)`, with the
  same sklearn version. It compresses 179 weights: the 1×1 convs, the depthwise and subsampling convs, and the
  projection. The rotary cos/sin tables are skipped because they are not divisible by 16. The encoder outputs match
  Core AI pal6_v2 to 0.035 mean |Δ| (below), so the LUTs are evidently the same. Reading the LUTs out of `main.mlirb`
  to prove bit-identity and use `mode="unique"` was not needed.
- **Multifunction package:** the five buckets go into one `.mlpackage` (`ct.utils.save_multifunction`, function
  `encoder_<N>s`, `MLModelConfiguration.functionName`). The weights are deduplicated: **171.4 MB** for five buckets,
  vs 168.6 MB for one bucket and 169.4 MB for the Core AI pal6_v2 asset.

## Results

Machine: load average 1.6–3.4, with `Soroka Dev` running (idle) and no other bench or agent jobs. Every ANE compile
ran alone, under a 200–300 s watchdog. None came close to it, and ANECompilerService stayed idle between runs.
Swift = `bench.swift`: `MLModel.prediction` with preallocated `outputBackings`, real speech padded into the bucket,
median of 200–1000 calls. Python = `encode.py`: `predict` round trip on one real clip, median of 20 calls, the same
kind of number as the Core AI column (`AIModel` from Python, same process type, same minute).

### Placement and load

| model | ops on ANE (MLComputePlan) | not on ANE | cold first load (ANE compile) | warm load |
|---|---|---|---|---|
| 2 layers, 5 s, fp16 / pal6 | 162 / 162 | `less` (int32 length mask) on CPU | 0.62 / 1.10 s | 0.01 s |
| 16 layers, 5 s, fp16 | **1170 / 1171** | `less` on CPU | **4.0 s** | 0.04 s |
| 16 layers, 5 s, pal6 | **1170 / 1171** (+179 `constexpr_lut_to_dense`, folded at load) | `less` on CPU | **7.4 s** | 0.07 s |
| 16 layers, pal6, 10 / 15 / 20 / 30 s | 1170 each | `less` on CPU | 8.5 / 8.7 / 9.5 / 10.2 s | 0.2 s |
| Core AI pal6_v2 (all 5 buckets, one asset) | all (Core AI) | the same int32 cast | **65 s** in this session (fresh Python process name); 69–121 s first run (METRICS, Bench/README) | 0.01–0.6 s |

- Core ML placed the whole encoder on the ANE by itself. The only exception is the int32 `idx < length` compare,
  which is also the one non-ANE op in Core AI ("ANE I/O op can only do F16 MemRef <-> F32 Tensor cast").
- The ANE compile through Core ML takes seconds per bucket: about 45 s for all five buckets if compiled one after
  another. Core AI needs 58–121 s. The ANE program cache is per process, like Core AI's: the Python run recompiled
  what the Swift bench had compiled.
- `.all` gave the same placement and speed as `cpuAndNeuralEngine`, but it is a separate cache entry and compiles
  again.

### Latency (encoder call, ms)

| bucket | Core AI pal6_v2 ANE (Py, same session) | Core AI pal6_v2 (RESULTS_palettize.md) | **Core ML pal6 ANE (Swift)** | Core ML pal6 ANE (Py) | Core ML fp16 ANE (Swift) | Core ML pal6 CPU (Swift) |
|---|---|---|---|---|---|---|
| 5 s | 6.53–6.68 | 6.29 | **5.32** (P95 5.35–5.40) | 5.48–5.49 | 7.27 (Core AI fp16: 8.48) | 28.8 (Core AI pal6 CPU: 38) |
| 10 s | 13.91 | – | **12.80** (P95 13.09) | 13.01 | – | – |
| 15 s | 25.24 | 24.69 | **24.82** (P95 24.98) | 25.15 | – | – |
| 20 s | 38.36 | – | 39.51 (P95 39.72) | 39.95 | – | – |
| 30 s | 67.5 | – | 77.2 (P95 78.0) | 73.3 | – | – |

Core ML matches Core AI and is faster on the short buckets that dictation mostly uses. On 20/30 s it was 3–14 %
slower without the attention blocks; with them 20 s is on par and 30 s within 3 % (follow-up below).

### Parity and WER (FLEURS-ru 100, real speech)

Same PyTorch fp32 greedy RNN-T decoder/joint for every encoder (`decode.py`), so transcript differences come from the
encoder only. WER/CER/punctuation F1 come from `Bench/scripts/score.py`, as in METRICS.

| encoder | mean \|Δ\| vs PyTorch fp32 | per-frame cosine mean / min | transcripts = PyTorch | WER / CER / punct F1 |
|---|---|---|---|---|
| PyTorch fp32 (CPU) | – | – | – | 4.74 / 1.56 / 84.6 |
| Core AI pal6_v2, ANE | 0.144 | 0.9973 / 0.945 | 91/100 | **4.95** / 1.67 / 84.7 (= METRICS, app path) |
| **Core ML pal6, ANE** (multifunction) | 0.145 | 0.9973 / 0.960 | 90/100 | **5.11** / 1.70 / 84.3 |
| Core ML pal6 vs Core AI pal6_v2 directly | **0.035** (max 1.04) | 0.99981 / 0.991 | **92/100 identical** | – |

- 5 s bucket on 20 clips truncated to 5 s: Core ML pal6 ANE vs Core AI pal6_v2 ANE has mean |Δ| 0.034 and cosine
  0.9998, and **20/20 transcripts are identical**. Against PyTorch: Core ML pal6 ANE 0.149 (19/20), Core AI 0.143
  (19/20), Core ML fp16 ANE 0.121 (20/20), Core ML pal6 CPU 0.084 (20/20).
- The +0.16 pp WER is 3 words out of 1896. The 8 transcripts that differ have 25 errors with Core ML and 22 with Core
  AI. Examples: «поднагорьями» vs «под нагорьями», «Целых» vs «Целые»; one clip goes the other way («Тендулкар» vs
  «Тен Дулкар»). That is within the fp16 numerics, since Core AI vs PyTorch fp32 already differs in 9 transcripts.
  Before shipping, this would need a run on the full sets (FLEURS 775, Golos crowd/farfield) through the app's Swift
  decoder.

## Pitfalls found

- **coremltools Python segfault:** `MLModel.predict` with fresh numpy inputs on every call crashed the process
  (`_PyObject_Free` from `-[MLFeatureValue dealloc]` in `MLE5ExecutionStream resetAfterLingering`). Core ML releases
  the input bindings lazily on a background queue, after Python has freed the arrays. Keeping the inputs alive fixes
  it (`encode.py`). The bug is in the Python binding, not a Swift-app concern, but a Swift runner should also keep
  its input `MLMultiArray`s alive across calls (preallocated, as `CoreAIRunner` does).
- `sklearn` k-means on the small blocks (depthwise convs) makes pal6 slow: 11 min per 16-layer bucket. Memoizing per
  weight cut the other four buckets to about 13 s each.
- `out/enc/dbg` is a leftover 2-clip debug run (in the gitignored `out/`).

## Verdict for GigaAM

**Go, technically.** Through Core ML (macOS 15 opset), the shipped pal6_v2 graph:

- runs fully on the ANE;
- has the same size (171 MB for five buckets vs 169 MB);
- is as fast or faster on 5–15 s (5.3 vs 6.3–6.7 ms for 5 s), on par on 20 s and ≤ 3 % slower on 30 s with the
  attention blocks (follow-up below);
- gives the same encoder outputs as Core AI (cosine 0.9998);
- gives WER within 3 words on FLEURS-100;
- compiles for the ANE about 10× faster on first load (seconds per bucket).

Unknowns:

- an actual macOS 26 ANE compiler, which this probe could not run;
- other chips (M1–M3 have different ANE generations; only M4 was tested);
- the full RU test sets through the app's Swift decoder;
- memory: a long-run leak check like the Core AI IOSurface one was not done.

## Follow-up (2026-10-08, evening): attention blocks, decoder/joint step, cold compile

```sh
uv run export.py --buckets 5 10 15 20 30 --variants pal6 --multi --tag b    # blocked attention -> enc_pal6b_16l_multi
uv run export_step.py                                                        # decoder + joint -> out/step_fp16.mlpackage
uv run step_parity.py coreml out/step_fp16.mlmodelc --enc coreml_pal6multi_ne --tag step_coreml
../../.venv/bin/python step_parity.py coreai ../out/e2e_rnnt/gigaam_v3_e2e_rnnt_step_fp16.aimodel --tag step_coreai --replay step_coreml
uv run step_parity.py compare step_coreml step_coreai
swiftc -O coldload.swift -o out/coldload && python3 coldload.py $PWD/out/enc_pal6b_16l_multi.mlmodelc encoder_5s,encoder_10s,encoder_15s,encoder_20s,encoder_30s
```

K-means results are now memoized per weight content on disk (`kmeans_memo.py`, `out/kmeans_memo.pkl`): the first
pal6 bucket takes 11–25 min (25 min with another export competing for the CPU), every later bucket or rerun ~20 s.

### Attention blocks in the traced graph

`_attention_static` = `rnnt_common.Encoder._attention` with `t = int(x.shape[1])`; the trace bakes in the static T' and
the 20/30 s buckets get the query blocks (op census of a 2-layer 30 s probe: 20 matmul / 10 softmax = 5 blocks per
layer). Same math: FLEURS-ru 100 encoder outputs, WER and transcripts are identical to the first export (below).
Placement unchanged: 1170 ops on the ANE per bucket in the old graph, 1298 (20 s) / 1586 (30 s) with the blocks, plus
179 `constexpr_lut_to_dense` (folded at load) and the int32 `less` on the CPU. Size 171.6 MB (multifunction).

Latency, encoder call, ms (load average 3–6, another export running k-means on the CPU, so all columns are slower
than the idle table above; compare within a row):

| bucket | Core ML, no blocks (Swift) | **Core ML, blocks (Swift)** | Core ML, blocks (Py) | Core AI pal6_v2 (Py, same minute) |
|---|---|---|---|---|
| 5 s | 7.11 | 7.03 | 7.56 | 9.26 |
| 10 s | – | 16.08 | 16.06 | 18.45 |
| 15 s | – | 27.91 | 29.37 | 28.20 |
| 20 s | 44.93 (P95 47.4) | **39.60** (P95 41.4) | 40.47 | 40.92 |
| 30 s | 83.09 (P95 88.4) | **75.49** (P95 77.8) | 73.64 | 71.35 |

The blocks make 20 s 12 % and 30 s 9 % faster. Against Core AI in the same minute: 5–10 s 13–18 % faster, 15–20 s
equal, 30 s +3 %.

| FLEURS-ru 100 (PyTorch decoder) | mean \|Δ\| vs fp32 | cosine mean / min | = PyTorch | WER / CER / punct F1 |
|---|---|---|---|---|
| Core AI pal6_v2 ANE (rerun) | 0.144 | 0.99734 / 0.945 | 91/100 | 4.95 / 1.67 / 84.7 |
| Core ML pal6, blocks, ANE | 0.145 | 0.99733 / 0.960 | 90/100 | 5.11 / 1.70 / 84.3 |
| Core ML blocks vs Core AI directly | 0.035 | 0.99981 / 0.991 | 92/100 identical | – |

### Decoder + joint step (`export_step.py`)

`rnnt_common.Decoder` (one explicit LSTM step + `head.joint.pred`) and `rnnt_common.Joint`, traced, fp16 compute,
the IO of `gigaam_v3_e2e_rnnt_step_fp16.aimodel` (token int32 [1,1], h/c fp16 [1,1,320] → decoder_out, h_out,
c_out; encoder_frame + decoder_out fp16 [1,320] → token_logits [1,1025]). One multifunction package (`decoder`,
`joint`), **3.17 MB** (Core AI 3.17 MB). `MLComputePlan` on `cpuOnly`: 27 + 3 ops, all CPU.

Parity on FLEURS-ru 100 (greedy RNN-T over the saved Core ML encoder outputs, decoder AND joint from each backend;
then the Core AI step replays the Core ML run's 6165 decoder and 34 113 joint inputs call by call):

| | Core ML step vs Core AI step |
|---|---|
| decoder outputs (decoder_out, h, c) | max \|Δ\| 0.125 (fp16 ulp of large cell values), mean 8.7e-5 |
| joint logits | **bit-identical** (max \|Δ\| 0) |
| greedy transcripts | **100/100 identical** |
| call latency, Python (CPU) | decoder 0.063 vs 0.20 ms, joint 0.040 vs 0.15 ms |
| call latency, Swift (`bench.swift`, CPU) | decoder 0.088 ms (P95 0.18), joint 0.061 ms (P95 0.10) |

**Full RU recognizer in Core ML** (Core ML encoder with blocks on the ANE + Core ML step on the CPU, Python greedy):
FLEURS-ru 100 WER **5.11** / CER 1.70, the same as with the PyTorch decoder. The app's hybrid decoder
(`RNNTStepMath`, joint in Swift from `rnnt_step_weights.f16`) needs only the `decoder` function from the model; the
weights file is runtime-independent.

### Cold compile (first load with an empty Core ML cache)

Core ML caches the specialized program per process name (bundle ID for an app) and OS build in
`~/Library/Caches/<name>/com.apple.e5rt.e5bundlecache/<build>/<model hash>/<function hash>.bundle/H16G.bundle`
(`main_ane`, weights). A second process with the same name loads in 40–60 ms; a copy of the binary under a new name
compiles again, like Core AI. `coldload.py` copies `out/coldload` under a fresh name, loads every function one after
another, then reloads (warm) and runs one call each. The bundle is written in the background after the load: a
process that exits right away leaves an incomplete entry (the cl_* dirs are 12–160 KB), the long-running `bench`
process left ~450 MB per Parakeet function. The cache is ordinary user cache; the probes' entries:
`~/Library/Caches/{bench,bench_copy,cl_*}` (7.7 GB, safe to delete).

| model | Core ML cold (fresh name), sum of functions | warm | Core AI first-run preparation (METRICS §4) |
|---|---|---|---|
| GigaAM encoder, 5 buckets | **52.2 s** (8.2 / 9.0 / 9.3 / 10.1 / 15.5 s) | 0.2 s per bucket | 69 s (65–121 s) |
| GigaAM step (CPU) | 0.04 s | 0.4 ms | (CPU JIT, ~0.1 s) |

Load average 2.3–3 during these runs.
