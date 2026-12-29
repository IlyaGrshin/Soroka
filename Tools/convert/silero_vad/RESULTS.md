# Silero VAD v6 → Core AI

> **0.2.5:** the Core AI exporter (`.aimodel`, coreai-torch / coreai-opt) was removed; the model ships as Core ML only (`coreml/export.py`, see `../README.md`). Numbers and commands below that concern `.aimodel` are historical; scripts they name may no longer exist.

> **2026-12-15:** the exporter now takes `silero-vad` 6.3: same network and IO, new weights (upstream: short pauses and quiet speech detected better, fewer false positives). `coreml/export.py` parity vs the 6.3 JIT: max |Δp| 9.5e-7. The parity and latency tables below were measured on 6.2.3. Dictation A/B (`Bench/results/silero63_1215`), WER 6.2.3 → 6.3, both with the VAD input normalized: FLEURS-ru 100 5.26 → 5.52, at −30 dB 5.94 → 6.15, Golos farfield 100 8.67 → 6.79.

Source: `silero-vad` 6.2.3 (PyPI, MIT). Weights and network come from the bundled `silero_vad.jit`, using the 16 kHz branch.
Toolchain: `coreai-torch` 0.4.3, `coreai-opt` 0.3.0, `coreai-core` 1.0.0b3, torch 2.13.0 (macOS 27, M4).
`apple/coreai-models` has no Silero/VAD recipe. Only the generic state pattern was reused: state is a buffer mutated with `copy_`, which the converter maps through `state_names=`.

```
uv run export.py     # -> out/*.aimodel + out/model.json  (~2 s total)
uv run parity.py     # parity + latency; each Core AI config in its own subprocess
```

## Conversion

`torch.export` can't trace the TorchScript model because of Python control flow: the sample-rate switch, lazy state, and an internal context buffer. `common.py` re-implements the 16 kHz network in plain PyTorch:
reflect-pad → STFT-as-conv1d (fixed basis [258,1,256], hop 128) → magnitude → 4× Conv1d+ReLU → LSTMCell(128) → ReLU → 1×1 conv → sigmoid.
It then copies the JIT weights. Streaming the re-implementation against the JIT model over 5 s of noise gives a **max |diff| of 0.0 (bit-identical)**. The reflect pad is written as an explicit `flip` of `audio[511:575]`.

IO for function `main` (full details in `out/model.json`):

| | stateful (recommended) | explicit |
|---|---|---|
| inputs | `audio` [1,576] | `audio` [1,576], `state_in` [2,1,128] |
| outputs | `prob` [1,1] | `prob` [1,1], `state_out` [2,1,128] |
| state | `state` [2,1,128] mutable, zero-init, updated in place | caller feeds `state_out` back in |

- `audio` is the previous 64 samples (zeros at stream start) followed by 512 new samples, as float PCM in [-1, 1]. 16 kHz, 32 ms hop.
- The state layout is `[0]=h, [1]=c`, batch 1, hidden 128. Reset the state and the context together.
- Tensor dtype is float32 in the `fp32` files and float16 in the `fp16`/`int8` files.
- Thresholds are the upstream defaults: on 0.5, off 0.35, min speech 250 ms, min silence 100 ms, pad 30 ms.

Files in `out/`:

| file | size |
|---|---|
| `silero_vad_v6_fp32.aimodel` | 1.2 MB |
| `silero_vad_v6_fp16.aimodel` | 624 KB |
| `silero_vad_v6_int8.aimodel` | 520 KB (weight-only int8; the STFT basis stays fp16) |
| `*_explicit.aimodel` | same sizes |

## Parity (vs original `silero_vad.jit`, fp32, streaming)

Test audio is 278 s (8693 windows) built from three sources:
- 10 TTS sentences (`say -v Milena`, `say -v Samantha`) plus 18 `Bench/data/tts` clips, each played twice.
- Gaps of 0.3–3 s between clips: digital silence, white noise at −50/−35/−25 dBFS, brown noise at −30 dBFS, and a tone chord at −25 dBFS.
- A −60 dBFS noise floor throughout, and −30 dBFS white noise over the last third.

The reference finds 101 speech segments (68% speech). Segments come from silero's own `get_speech_timestamps_from_probs` with default parameters.

| asset (stateful; explicit gives identical numbers) | unit | windows | max \|Δp\| | mean \|Δp\| | window @0.5 agree | segments |
|---|---|---|---|---|---|---|
| fp32 | cpu_only | 8693 | <5e-5 | 0 | 100% | 101/101, identical |
| fp32 | default / ANE / GPU | 1980 | <5e-5 | 0 | 100% | identical |
| fp16 | cpu_only | 8693 | 0.061 | 0.0008 | 99.91% | 101/101; 99.95% sample agreement; max boundary shift 32 ms (1 window) |
| fp16 | default / GPU | 1980 | 0.0039 | 0.0001 | 100% | identical |
| fp16 | pref ANE | 1980 | 0.016 | 0.0004 | 100% | identical |
| int8 | cpu_only | 8693 | 0.160 | 0.0034 | 99.79% | 101/101 but one boundary moved by 7.1 s (a pause was merged/split differently) |

Non-CPU units were capped at about 3000 calls per process; the reason is under "Runtime issues" below.

int8 brings no real benefit at this size (saves 100 KB) and costs accuracy. **Don't use it.**

## Latency per 32 ms window (median / p95 over 1000 calls, Python `await` round trip)

Other heavy jobs were running at the same time, so treat these numbers as indicative.

| asset | cpu_only | default | pref ANE | pref GPU |
|---|---|---|---|---|
| fp32 stateful | **66 / 75 µs** (79/112 on a re-run) | 1136 / 1460 | 661 / 732 | 744 / 1165 |
| fp16 stateful | 60 / 68 µs | 1031 / 1120 | 1684 / 2439 | 1185 / 1451 |
| fp16 explicit | 64 / 73 µs | 785 / 1115 | 1606 / 2088 | 1055 / 1298 |
| fp32 explicit | 129 / 229 µs | 1314 / 1650 | 1520 / 1828 | 1166 / 1288 |
| int8 stateful | 61 / 101 µs | ~1.1 ms | ~1.1 ms | ~1.1 ms |
| torch JIT (CPU) | 69–120 µs | | | |

Load time is 6–300 ms.

**Recommendation: `silero_vad_v6_fp32.aimodel`, stateful, specialized `cpuOnly`.**
- It is bit-exact against PyTorch.
- It takes about 0.07 ms per 32 ms window, roughly 0.2% of one core in real time.
- It is 10–25× faster than the GPU/ANE dispatch overhead.
- It avoids the IOSurface leak described under "Runtime issues".

Use fp16 on cpuOnly only if 600 KB matters; it is fine in practice (same segments, ≤1-window boundary shifts). Mutable state is as fast as or faster than explicit state, and there's nothing to copy back.

## Runtime issues (CoreAIRuntime 1.0.0b3, Python binding)

### 1. Process abort: IOSurface exhaustion on default / GPU / ANE specializations

- **What happens:** after about 10–16k `main` calls in one process, CoreAIRuntime crashes with a Swift fatal error: `NDArray+SharedStorage.swift:108: Fatal error: Failed to allocate storage for NDArray ... shape: [1, 1] ... storageKind: ioSurface`. There is no Python traceback, and macOS shows a crash dialog.
- **Reproduced with:**
  - `silero_vad_v6_fp16.aimodel`, stateful, function `main`, `audio` f16 [1,576], state `state` f16 [2,1,128]. Default specialization, with or without `gc.collect()`.
  - `silero_vad_v6_fp16_explicit.aimodel` (`state_in`/`state_out` f16 [2,1,128]). Default specialization, crashed after 5–10k calls.
- **Cause:** each call allocates IOSurface-backed output NDArrays (`prob`, and `state_out` in explicit mode) that are never released. Growth was about 22–26 KB maxRSS per call on default/GPU/ANE.
- **Not affected:** `cpu_only` uses non-IOSurface storage and ran 30k calls without a crash.
- **How parity.py handles it:** each config runs in a subprocess, and non-CPU configs are capped at 3000 calls. No crashing configuration was run again after this.
- **For the Swift integration:** at 31 calls/s a stream would hit this within minutes. Use `cpuOnly`, and check whether the Swift API lets you reuse preallocated output buffers.

### 2. Small leak on `cpu_only`

- Measured over 2000 calls with the same input NDArray: about 1.3 KB/call stateful and 2.4 KB/call explicit (two outputs). That is roughly 150 MB per hour of continuous streaming.
- It appears to be a per-output allocation in the runtime or the binding.
- Re-check this in Swift. If it reproduces there, it needs an upstream report or a periodic reload.

## Files
- `common.py`: network re-implementation, state wrappers, JIT reference.
- `export.py`: export to Core AI (stateful/explicit × fp16/int8/fp32) and `out/model.json`.
- `parity.py`: audio synthesis, parity, segment comparison, per-unit latency in isolated subprocesses.
