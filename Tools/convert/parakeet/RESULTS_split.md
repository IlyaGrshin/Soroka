# Parakeet Unified EN: split assets that really run on the Neural Engine (2026-10-06)

Script: `split.py` (each build in its own process). Assets: `out/parakeet_unified_en_v2/`.
M4, macOS 27.0 (26A428), coreai-torch 0.4.3, coreai-opt 0.3.0, `coreai-build compile --architecture h16g`.

## Why the old pal6 asset loaded in ~25 s

It was never on the ANE. `coreai-build compile` of the old graph logs
`ANECCompileOffline() failed … aneCompileStatus=1` and silently falls back to MPSGraph on the **GPU** with dense fp16
weights: no `binary_0.llir.bundle` in the package, `resources.bin` ≈ 1.6 GB per encoder function → 9.6 GB for the
10-function asset, and the ~25 s per launch is MPSGraph loading those dense weights. The "ANE" timings in
RESULTS*.md for the Unified/Ultra encoders were in fact GPU timings. Weight *sharing* was not the cause — even
a single-function asset (`encoder_stream_560ms` only) compiled to 1.6 GB on the GPU.

Bisection (truncated encoders, `encoder_stream_560ms`, offline compile + ANE vs CPU outputs on real speech):

| variant | ANE compile | ANE vs CPU (corr / max\|Δ\|) |
|---|---|---|
| fp16, 24 layers | ok (1.27 GB) | 0.9998 / 0.13 |
| pal6 g16, 1–3 layers | ok | 0.993 / 15 (wrong) |
| pal6 g16, ≥ 4 layers; int8 per-channel; pal4 g16 | **fails** (GPU fallback) | – |
| pal6 per-channel, 24 layers | ok | 0.85 / 3 → streaming WER 14 % (4/100 empty) |
| pal6 g16, 1 layer, only weights feeding `conv2d` | ok | 0.99998 / 0.44 (exact) |
| pal6 g16, 1 layer, only weights behind `transpose` (nn.Linear) | ok | 0.993 / 15 (wrong) |
| **pal6 g16, 24 layers, linears as 1×1 convs** | **ok (515 MB)** | 0.99992 / 0.07 |

1. **A LUT weight behind the `transpose` that `nn.Linear` lowers to is miscomputed on the ANE, and from ~4 layers on the
   ANE compiler rejects the whole region.** Fix: `fastconformer.LinearConv` (Linear as a 1×1 conv; same math), so every
   palettized weight feeds `conv2d` directly (`IR: lut_users {'coreai.conv2d': 254}`).
2. **In-graph index math for the streaming chunk mask (`floor(idx / chunk)`) gave wrong attention masks when run from
   Swift** (Python's runtime gave correct outputs for the very same `.aimodelc` and input — some frames matched exactly,
   others had corr 0.2–0.6). The static window's mask is now a precomputed constant (`StaticEncoderFn(const_mask=True)`);
   Swift output == Python output bit for bit.
3. Weights with |w| > 6.55 still get NaN LUTs: coreai-opt's fast k-means rounds weights in **fp16** (`np.round(w, 4)`
   multiplies by 10⁴ → inf). 11 FF/pointwise matrices stay fp16, as before.

## Assets

| file | functions | size | `.h16g.aimodelc` |
|---|---|---|---|
| `parakeet_unified_en_stream_pal6.aimodel` | `encoder_stream_560ms` (ANE) | 501 MB | 515 MB, ANE region |
| `parakeet_unified_en_step_fp16.aimodel` | `decoder`, `joint` (CPU) | 16 MB | – (CPU, JIT 75 ms cold / 5 ms warm) |
| offline buckets `encoder_5s/15s/30s` | – | – | **not shipped**: the ANE compiler still fails on `encoder_5s` (`CompilationFailure`, element-type notes on the `length` mask) → GPU fallback, 3.9 GB |

The app only needs the streaming window (captions); calls use Parakeet Ultra. `ParakeetEngine.Assets` resolves
`<base>_{stream,offline}_<q>.aimodel` + `<base>_step_fp16.aimodel` next to the given URL (missing → the given asset).

## Before / after (live captions, 560 ms)

| | old `parakeet_unified_en_pal6` (10 functions) | new stream + step |
|---|---|---|
| where the encoder runs | GPU (ANE compile failed) | **ANE** |
| asset / AOT `.aimodelc` | 544 MB / 9.6 GB | 517 MB / 515 MB |
| warm load (every launch) | ~25 s | **0.19 s** (AOT cache) + 5 ms step |
| first load, AOT (ANE compiler warm / cold) | ~25 s | 1.4 s / see below |
| cold JIT (no `.aimodelc`) | minutes | 18.4 s (ANE compile), CPU bridge after 2 s |
| hop compute P50 / P95 (per 160 ms) | ~53 ms (pal6), 60 / 65 ms (fp16) | **14.4 / 15.9 ms** |
| streaming WER FLEURS / LS clean / LS other (100 each) | fp16: 5.38 / 2.21 / 4.40 | 5.89 / 2.26 / 4.46 |

* The FLEURS delta is palettization, not the ANE: the same asset on the CPU gives 5.80; the old pal6 recipe on the CPU
  gives 6.96 (the old pal6 streaming was never scored; only fp16 was). Offline pal6 vs fp16 was +0.09 (RESULTS_palettize.md).
* One cold first AOT load took 24 min (ANELargeModelCompilerService, idle most of the time) and was followed by a
  machine-wide ANE/GPU wedge (`kIOGPUCommandBufferCallbackErrorTimeout` for every ANE model, GigaAM too) that cleared
  by itself after a few minutes; not reproduced afterwards (fresh process name: 1.4–2.6 s). The CPU bridge
  (`ParakeetEngine.cpuBridgeAfter`, 2 s) covers a slow first compile: CPU hop P50 69 ms per 160 ms.

## Open

* Offline buckets on the ANE: apply the same constant-mask idea to the `length` key mask (precompute nothing — but
  replace the `floor` chain by integer-free comparisons), then retry `encoder_5s` alone.
* GigaAM rnnt pal6 also palettizes linears behind `transpose`: check its ANE vs CPU outputs (it compiles; WER was fine).
