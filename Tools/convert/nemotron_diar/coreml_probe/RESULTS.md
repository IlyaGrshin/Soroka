# Probe: Nemotron 3 Diarization (very_low, pal6) → Core ML on the Neural Engine (macOS 26 question, 2026-10-08)

Question: can the shipped `nemotron_diar_very_low_pal6.aimodel` (streaming step, static N = 264 + 264 + 6 + 2 = 536,
79 MB) run through Core ML (macOS 15 opset) on the ANE with the same size, speed and labels? Earlier probes:
`../../gigaam/coreml_probe/RESULTS.md`, `../../smart_turn/coreml_probe/RESULTS.md`.

```sh
uv run export.py --layers 2 --variant fp16          # 2-layer graph first (ANE compile 0.8 s)
uv run export.py --variant fp16                     # 31 layers, 200 MB
uv run export.py --variant pal6                     # -> out/nd_very_low_pal6.mlpackage, k-means ~4 min
swiftc -O bench.swift -o out/bench
python3 watchdog.py 300 out/bench out/nd_very_low_pal6.mlmodelc ne 500          # placement + latency
# streaming parity on YT-RU (numpy blueprint ../stream.py of the Swift NemotronDiarizer, one backend per process)
../.venv/bin/python ../parity.py --asset ../out/coreai/nemotron_diar_very_low_pal6.aimodel --unit ane --set ytru --id <id> --config very_low
python3 watchdog.py 900 .venv/bin/python stream_parity.py out/nd_very_low_pal6.mlmodelc --unit ne --ids <ids…> --tag coreml_pal6_ne
../.venv/bin/python torch_ref.py <ids…>                                          # fp32 PyTorch reference, same blueprint
uv run stream_parity.py --compare out/runs/coreml_pal6_ne ../out/coreai_runs/nemotron_diar_very_low_pal6_ane/very_low/ytru
python3 ../../gigaam/coreml_probe/coldload.py $PWD/out/nd_very_low_pal6.mlmodelc   # cold compile, fresh process name
```

Toolchain: coremltools 9.0, torch 2.13.0, Python 3.13, macOS 27.0 (26A428), M4. **Not run on macOS 26.**

## Graph and conversion

- **Same graph as the Core AI asset:** `../nd_model.StepANE` (ml-ane-transformers layout: activations [1, C, 1, S],
  linears as 1×1 conv, per-head `einsum` attention with keys on axis 1, RoPE rotate-half as a grouped 1×1 conv,
  LayerNorm by hand), `torch.jit.trace`, no shims. IO = the Core AI asset: `embeds` fp16 [1, 536, 512], `mask` fp16
  [1, 536] → `probs` fp16 [1, 4288, 8]. coremltools keeps `einsum` as a MIL op (496) and folds the hand-written
  channel LayerNorm into `layer_norm` + `batch_norm`; all of them run on the ANE.
- **pal6:** `palettize_weights` after conversion (k-means 6 bit, per_grouped_channel g16, threshold 1024), with the
  guards of `../export.py`: RoPE cos/sin, the rotate-half kernel and the proj / hidden / spk weights stay fp16,
  weights with |w| > 100 or non-finite values and NaN LUTs are skipped. Result: 125 LUT weights (4 per layer + the
  upsampler), 6 skipped, no NaN LUTs. coreai_opt's fast k-means had produced NaN LUTs for 4 FF2 matrices, which stay
  fp16 in the Core AI asset; coremltools' k-means palettizes them, so the LUTs are not identical to Core AI's.
- **Size: 77.9 MB** `.mlpackage` (Core AI 79 MB); fp16 199.8 MB.

## Results

### Placement and latency (per step = 0.48 s of audio)

| | ops on ANE (MLComputePlan) | not on ANE | step P50 / P95, ms |
|---|---|---|---|
| Core AI very_low_pal6, ANE (Python probe, same minute) | all (Core AI) | – | 20.4 / 20.8 (RESULTS.md, Swift: 18.9 / 21.7) |
| **Core ML pal6, ANE (Swift `bench.swift`)** | **2811 / 2813** (+125 `constexpr_lut_to_dense`, folded at load) | final `transpose` + `reshape` to [1, 8N, 8] on the CPU (cost share 0.001) | **18.7 / 20.3** |
| Core ML pal6, ANE (Python) | same | same | 19.0 / 21.2 |
| Core ML fp16, ANE (Swift, under load 8–15) | 2811 / 2813 | same | 26.9 / 27.6 |

Load average 2.1–2.4 for the first three rows. Under load (k-means of two exports on the CPU, load 5–8) both
runtimes slow down: Core ML 26.8–30.4 ms, Core AI (Python) 46–48 ms per step. The two CPU ops are the output
permute of a 34 k-element tensor; returning `probs` as [1, 8, 8, N] and permuting in Swift would remove them, not
worth it.

### Parity on YT-RU (4 × 5 min: yt_astrology_1, yt_movie_podcast_1, yt_sFt2qKDPrj4_1, yt_nr3hmL9bcPU_1)

The same numpy streaming blueprint (`../stream.py`: front end, speaker cache, FIFO; = the Swift `NemotronDiarizer`)
around each step; 10 ms speaker probabilities, 120 000 frames × 8 speakers.

| comparison | max \|Δp\| | mean \|Δp\| | binary agreement (p > 0.5) |
|---|---|---|---|
| **Core ML pal6 ANE vs Core AI pal6 ANE** | 0.36 | 1.3e-3 | **99.88 %** (per file 99.80–99.97 %) |
| Core AI pal6 ANE vs PyTorch fp32 | 0.74 | 2.1e-3 | 99.84 % (per file 99.60–99.98 %) |
| Core ML pal6 ANE vs PyTorch fp32 | 0.67 | 2.2e-3 | 99.81 % (per file 99.45–99.97 %) |

Core ML and Core AI are about equally close to fp32 (99.81 vs 99.84 %) and to each other (99.88 %): the LUTs differ
(k-means implementation, the 4 FF2 matrices), and both lose ~0.2 % of frames to 6-bit weights. Speaker
recurrence through the cache amplifies small differences into a few flipped frames; DER was not rerun.

### Cold compile

| | Core ML (fresh process name) | Core AI first-run preparation (METRICS §4) |
|---|---|---|
| very_low pal6 | **11.0 s** (14.8–29.6 s under load 5–15) | 35 s |
| warm load (same process name) | 0.14–0.2 s | 0.08 s |

## Verdict for Nemotron

**Go.** Through Core ML the shipped graph runs on the ANE (every compute op), at the same size (78 vs 79 MB), at the
same speed (18.7 vs 18.9–20.4 ms per step) and with 99.9 % of speaker-activity frames identical to Core AI (99.81 vs
99.84 % to fp32). First compile 11 s vs 35 s.

For production: keep the 4 NaN-LUT FF2 matrices fp16 as Core AI does if bit-closer labels to the current asset
matter (otherwise not needed: fp32 agreement is the same); run the YT-RU / AMI DER through the Swift pipeline with a
Core ML runner; file `nemotron_diar/nemotron_diar_very_low_pal6.mlmodelc` (or `.mlpackage` compiled on device) next to
the unchanged `*.f32` files.
