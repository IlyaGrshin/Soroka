# Probe: Smart Turn v3.2 → Core ML on the Neural Engine (macOS 26 question, 2026-10-08)

Question: can a Core ML `mlprogram` (macOS 15 opset, so it loads on macOS 26) of Smart Turn run on the ANE as fast as
the shipped Core AI asset? The previous probe (`../../silero_vad/coreml_probe/RESULTS.md`) showed that conversion works
but Silero stayed on the CPU. Smart Turn is the first ANE check, and it is bigger: a 4-layer Whisper-tiny encoder,
8 M parameters.

```sh
uv run export.py                    # -> out/smart_turn_v3_2_{fp32,fp16,fp16io}.mlpackage + .mlmodelc, ~3 s
uv run parity.py [--configs fp16io/ne …]   # 46 clips vs ONNX fp32 and Core AI fp16/ANE; one subprocess per config, 180 s timeout
swiftc -O bench.swift -o out/bench
python3 watchdog.py 180 out/bench out/smart_turn_v3_2_fp16io.mlmodelc ne 2000    # load, MLComputePlan placement, latency
```

Toolchain: coremltools 9.0, torch 2.13.0, transformers 4.57.3, Python 3.13, macOS 27.0 (26A428), M4. The graph is
`../model.py` (weights from `../out/weights_fp32.npz`), traced with `torch.jit.trace`, and **needed no shims**.
IO matches `smart_turn_v3_2_fp16.aimodel`: `input_features [1,80,800]` → `prob [1,1]`. Variants:
`fp16io` (fp16 compute + fp16 IO, like the Core AI asset), `fp16` (fp16 compute, fp32 IO), and `fp32`.

## Results

Machine: load average 1.5–3.3, with `Soroka Dev` running (idle) and no other bench jobs. Python = `MLModel.predict`
round trip (median of 200 calls), the same kind of number as `../parity.py` for Core AI. Swift =
`MLModel.prediction` with preallocated `outputBackings` (median of 500–2000 calls). Δp is measured on the 46 clips
of `../out/reference.npz`.

| asset / unit | size | ops on ANE (MLComputePlan) | first load (cold) / warm | median / P95 ms (Py) | median / P95 ms (Swift) | max \|Δp\| vs ONNX fp32 / vs Core AI ANE | agree @0.7 (ONNX / Core AI) |
|---|---|---|---|---|---|---|---|
| Core AI fp16 `.aimodel`, pref. ANE (same session) | 15.0 MB | all (Core AI) | 61 s first run (METRICS) / 0.86 s | 1.71 / 2.18 (earlier, idle: 1.48 / 1.56) | – | 0.017 / – | 46/46 / – |
| **Core ML fp16io**, `cpuAndNeuralEngine` | 16.1 MB | **113 / 113** | **0.46–0.48 s** / 0.03–0.06 s | **1.39 / 1.47** | **1.37 / 1.39** | 0.020 / 0.003 | 46/46 / 46/46 |
| Core ML fp16 (fp32 IO), `cpuAndNeuralEngine` | 16.1 MB | 115 / 115 (IO casts too) | 0.49 s / – | 1.38 / 1.41 | 1.38 / 1.42 | 0.020 / 0.003 | 46/46 / 46/46 |
| Core ML fp16io, `all` | 16.1 MB | 113 / 113 | 0.48 s | 1.39 / 1.42 | 1.38 / 1.40 | same as NE | same |
| Core ML fp16, `cpuOnly` | 16.1 MB | 0 (CPU) | 0.06 s | 3.49 / 3.68 | 3.51 / 3.62 | 0.035 / 0.048 | 46/46 (45/46 @0.5) |
| Core ML fp32, `cpuOnly` | 32.1 MB | 0 (CPU) | 0.07 s | 6.41 / 6.53 | 6.57 / 6.72 | 1e-5 / 0.017 | 46/46 |
| Core ML fp32, `all` | 32.1 MB | 0 (all 114 on the **GPU**) | 0.09 s + 2.1 s first call | 4.11 / 4.77 | 3.91 / 3.98 | 0 / 0.017 | 46/46 |
| Core ML fp32, `cpuAndNeuralEngine` | 32.1 MB | 0 (CPU: no fp32 op is ANE-eligible) | 0.07 s | – | 6.59 / 6.76 | – | – |

- **Placement:** with fp16 weights, `MLComputePlan` puts every op on the ANE (113 of 113, cost share 1.0), including
  the rank-2 head that Core AI's CPU backend refuses to load. Core ML chose the ANE by itself, with no forcing. fp32 never
  goes to the ANE. On `.all` it goes to the GPU, and the GPU's first call costs 2.1 s.
- **Speed:** on the ANE, Core ML matches Core AI and is even slightly faster (1.37–1.39 ms vs 1.48–1.71 ms per call).
  The model call is a small part of the ~10 ms in-pipeline decision (`METRICS.md`: front end + ANE sharing with GigaAM).
- **First load:** a cold ANE compile through Core ML takes **0.46–0.49 s**. Core AI's first-run preparation for Smart
  Turn is 61 s (`METRICS.md`, MPSGraph + ANECompilerService). Warm loads take 0.03–0.06 s. Core ML's ANE cache is per
  process, like Core AI's: the first Swift run recompiled, at 0.46 s, after the Python runs had compiled the same
  `.mlmodelc`.
- **Parity:** Core ML ANE vs Core AI ANE differ by at most 0.003 in probability (mean 0.0006), and every decision at
  0.5 / 0.7 / 0.9 agrees. Against ONNX fp32 the differences are the same as Core AI's (max 0.020 vs 0.017).
- **fp16 IO vs fp32 IO:** no difference in speed. fp32 IO adds 2 cast ops, which also run on the ANE.

## Verdict for Smart Turn

Smart Turn could run on macOS 26 through Core ML **on the ANE, at the same size (16 MB vs 15 MB) and the same speed,
with identical decisions**. It needed no conversion shims, and its first load is much cheaper than Core AI's.
**Not run on an actual macOS 26 machine**: the ANE compiler in macOS 26 may behave differently from the one in macOS 27.
