# Probe: Silero VAD v6 → Core ML (macOS 26 fallback question)

Question: could Soroka run on macOS 26 (Core ML only, no Core AI)? First and smallest probe: the same Silero VAD
network as `../` (16 kHz branch, explicit state), exported to a Core ML `mlprogram` and compared with the Core AI asset.

```
uv run export.py    # -> out/*.mlpackage + out/*.mlmodelc (xcrun coremlcompiler), out/sizes.json, ~1 s
uv run parity.py    # parity vs silero_vad.jit + Python MLModel latency, one subprocess per (variant, unit)
swiftc -O bench.swift -o out/bench && out/bench out/silero_vad_v6_fp32.mlmodelc 5000   # Swift latency + MLComputePlan
```

Toolchain: coremltools 9.0, torch 2.13.0 (coremltools warns it is tested up to 2.7; no problems seen), Python 3.13,
macOS 27.0, M4. Deployment target `ct.target.macOS15` → spec version 9, opset `CoreML8` (iOS 18 / macOS 15), so the
packages should load on macOS 26. **Not tested on an actual macOS 26 machine.**

IO matches `silero_vad_v6_*_explicit.aimodel`: `audio` f32 [1,576], `state_in` f32 [2,1,128] → `prob` f32 [1,1],
`state_out` f32 [2,1,128]. All Core ML variants keep fp32 IO; fp16 is the compute precision, with casts inside.

## Results

Audio: *synth* is the same 278 s mix that `../parity.py` used (8693 windows, 101 reference segments). *real* is 8 FLEURS
ru + 8 FLEURS en clips from `Bench/manifests` plus `Bench/data/tts/call_mic.wav`, separated by 1 s gaps (217 s, 6789
windows, 42 segments). Reference: `silero_vad.jit`, fp32, streamed. Segments come from silero's
`get_speech_timestamps_from_probs` with default parameters.

| asset | size | max \|Δp\| synth / real | segments synth / real | CPU µs (Py / Swift) | «ANE» µs (Py / Swift) |
|---|---|---|---|---|---|
| Core AI fp32 explicit `.aimodel` (`../RESULTS.md`) | 1.2 MB | <5e-5 / – | identical / – | 129 (stateful 66) / ~100 | 1520 (stateful 661) / – |
| Core AI fp16 explicit | 624 KB | 0.061 / – | 101/101, shift ≤32 ms / – | 64 / – | 1606 / – |
| **Core ML fp32** `.mlpackage` | 1.23 MB (mlmodelc 1.23 MB) | 1.9e-6 / 1.9e-5 | identical / identical | **46 / 39** | 112\* / 38 (runs on CPU) |
| Core ML fp16 | 623 KB | 0.070 / 0.094 | 101/101, shift 32 ms / 41 of 42 | 58 / 41 | 59 / 40 (runs on CPU) |
| Core ML pal8 k-means (STFT basis left fp16) | 391 KB | 0.061 / **0.87** | 101/101, shift 96 ms / 45 of 42 | 56 / – | 56 / – |
| Core ML pal6 k-means (basis fp16) | 330 KB | 0.44 / 0.64 | 100 of 101 / 40 of 42 | 58 / 42 | 59 / 41 |
| Core ML pal8_all (basis palettized too) | 327 KB | 0.097 / 0.85 | 101/101 / 45 of 42 | 60 / – | 59 / – |
| Core ML pal6_all | 249 KB | 0.29 / 0.67 | 99 of 101 / 42/42, one boundary moved 9.4 s | 59 / – | 60 / – |
| Core ML unique6 (`mode="unique"` on decompressed pal6) | 330 KB | same as pal6 (bit-identical output) | same as pal6 | 60 / – | 59 / – |

- Py = `MLModel.predict` round trip in Python (median of 2000 calls), the same kind of number as the Core AI column.
  Swift = `MLModel.prediction(from:options:)` with preallocated inputs, `outputBackings`, and the state copied back with
  memcpy (median of 5000 calls; p95 is 42–46 µs everywhere). \*The 112 µs is a warm-up/noise outlier (p95 396 µs). The
  other units give the same 46 µs, and the Swift run shows the model on the CPU.
- Machine load: load average 4–7 during the runs (`Soroka Dev` and other jobs running). The Core AI numbers in `../RESULTS.md`
  were also taken under load. Treat both as indicative; the ranking is clear.
- Memory: maxRSS growth is ≤0.2 KB/call during the first pass and ~0 afterwards, on every unit. There is no counterpart
  to the Core AI IOSurface leak, because Core ML never leaves the CPU here.
- `cpuAndGPU` and `all` give the same latency and the same probabilities as `cpuOnly`.

## What differed from Core AI

1. **Conversion needed one shim.** `torch.jit.trace` lowers `nn.LSTMCell` to `aten::unsafe_chunk`, and coremltools 9.0
   has no converter for it. `export.py` registers an equal-split converter (`mb.split`), about 8 lines. After that the
   graph is plain ops: 6 conv, 2 linear, sigmoid/tanh/mul/add for the LSTM, plus slice/reverse/concat/sqrt. There is
   no `lstm` op and there were no other warnings beyond "Tuple detected at graph output".
2. **State:** explicit state works the same as in Core AI. Core ML's mutable state (`ct.StateType`, iOS 18) only allows
   fp16 state, so a bit-exact fp32 stateful variant is impossible. It was not built; explicit state is what Soroka
   ships anyway.
3. **Placement:** Core ML decides placement and cannot be forced. `MLComputePlan` puts all 41 ops on the CPU under every
   `computeUnits`:
   - fp32: no op is ANE-supported.
   - fp16: 40 of 41 ops are ANE-supported; the exception is one `conv`, most likely the k=256/stride-128 STFT conv.
     The cost model still picks the CPU for everything.

   Core AI's `pref ANE` actually dispatched the model and paid ~0.7–1.6 ms. Core ML avoids that trap by itself, but
   **this probe says nothing about how the ANE compiler behaves through Core ML**.
4. **Speed:** Core ML on the CPU is as fast as or faster than Core AI on the CPU (39–46 µs vs 66–129 µs per window).
   fp32 is bit-exact to ~2e-5.
5. **Palettization path works:** `palettize_weights` with kmeans 8/6-bit, `op_name_configs` to exclude the STFT conv,
   `decompress_weights`, and `mode="unique"` re-finding the 64-entry LUT (identical output) all ran. For Silero, though,
   it is harmful: per-tensor LUTs on a 300k-parameter LSTM net move probabilities by up to 0.87 on real speech and add
   or drop segments. **Ship fp32** (1.2 MB). fp16 is acceptable, as with Core AI.

## What this does and doesn't tell us about the bigger models

- **Does:** the PyTorch → coremltools → `.mlpackage` path for the iOS 18 opset works on this toolchain (torch 2.13). It
  needs per-model op shims, as `unsafe_chunk` did here. Explicit-state IO maps 1:1, and CPU inference is at least as
  fast as Core AI. For CPU-pinned small models (Silero, probably Smart Turn on CPU), macOS 26 support would be cheap.
- **Doesn't:** every Soroka model that matters for speed runs on the ANE: GigaAM pal6, Parakeet's shared ANE asset, and
  Nemotron low_pal6. Silero never reached the ANE through Core ML, so the following remain untested:
  - whether Core ML places those graphs on the ANE at all;
  - their compile time and first-load (`.mlmodelc` → ANE) cost;
  - whether the ANE-specific export tricks in `Bench/README.md` (fp16 LUTs, Linear→1×1 conv, constant chunk masks,
    time-last masks) carry over;
  - Parakeet's 560 ms streaming state;
  - palettized-LUT accuracy on the ANE.

  The iOS 18 opset has 6-bit LUT palettization, including per-grouped-channel LUTs (`constexpr_lut_to_dense`), so the
  pal6 format itself can probably be expressed. Whether the macOS 26 ANE compiler runs it as fast as Core AI does on 27
  is the open question.
- **Next informative probe:** Smart Turn (~15 MB, a Whisper-style encoder classifier, fp16) on `cpuAndNeuralEngine`.
  It is small enough to compile safely and big enough that the cost model should pick the ANE. Check `MLComputePlan`
  placement, load/compile time and latency against its Core AI number. After that, the GigaAM encoder (pal6, one fixed
  chunk shape) is the probe that actually decides the macOS 26 question. Compile one model at a time, per the ANE hang
  warning in `CLAUDE.md`.
