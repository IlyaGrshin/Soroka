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
- **One difference:** `torch.jit.trace` sees `x.shape[1]` as a traced value, not a Python int, so the 20/30 s
  query-block split of the attention (`ATT_MAX_SCORES`) is not taken. The Core ML 20/30 s buckets therefore use the
  full [1, 16, T, T] attention. The math is the same, and RESULTS_palettize.md calls the blocks a precaution. All
  buckets compiled for the ANE without them.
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

Core ML matches Core AI and is faster on the short buckets that dictation mostly uses. On 20/30 s it is 3–14 %
slower, probably because those buckets lack the attention blocks (see above). This was not checked further.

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
- is as fast or faster on 5–15 s (5.3 vs 6.3–6.7 ms for 5 s) and 3–14 % slower on 20/30 s;
- gives the same encoder outputs as Core AI (cosine 0.9998);
- gives WER within 3 words on FLEURS-100;
- compiles for the ANE about 10× faster on first load (seconds per bucket).

Unknowns:

- an actual macOS 26 ANE compiler, which this probe could not run;
- other chips (M1–M3 have different ANE generations; only M4 was tested);
- the full RU test sets through the app's Swift decoder;
- memory: a long-run leak check like the Core AI IOSurface one was not done.
