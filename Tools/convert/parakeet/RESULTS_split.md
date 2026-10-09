# Parakeet Unified EN: split assets that really run on the Neural Engine (2026-10-06)

> **0.2.5:** the Core AI exporter (`.aimodel`, coreai-torch / coreai-opt) was removed; the model ships as Core ML only (`coreml/export.py`, see `../README.md`). Numbers and commands below that concern `.aimodel` are historical; scripts they name may no longer exist.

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
| `parakeet_unified_en_offline_pal6.aimodel` | `encoder_5s/15s/30s` (ANE), weights shared | 553 MB | 632 MB, 3 ANE regions (v1 `_104602`; v2 `_115151` built, AOT pending — see below) |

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

## Offline buckets on the ANE (2026-10-06, `probe_offline.py` 1–2-layer probes: compile 1–2 s, ANE vs CPU on real speech)

| probe (1 layer unless noted) | ANE compile | ANE vs CPU, valid frames (corr min) |
|---|---|---|
| 5 s (63 frames), length masks as before | ok | **−0.02** (frames 16–21 of 29 wrong) |
| 15 s / 30 s | **fails** (`CompilationFailure`, GPU fallback) | – |
| 15 s / 30 s, blocked rel-shift | ok | – |
| 5 s, masks: none / key only / conv only | ok | 0.9999 |
| 5 s, subsampling mask only (`x * m[None,None,:,None]` on `[1,C,T,F]`) | ok | **−0.02** |
| 5 s, floor-free comparisons; key bias `[1,1,T,T]`; int32 vs fp16 `length` | ok | −0.02 (no change) |
| **5 s / 30 s, subsampling time-last `[1,C,F,T]`** | ok | **0.9999 / 1.0000**; 2 layers pal6: 0.9999 |

1. The `[T·(2T−1)]` flattened reshape of the relative shift fails the ANE compiler from T = 188 → `rel_shift` per row
   block (≤ 16 384 elements, bit-exact). With it the 3-bucket asset compiles: 632 MB `.aimodelc`, shared
   `resources.bin` 579 MB, 3 ANE regions, no warnings.
2. The ANE multiplies the subsampling's time pad mask into the wrong frames when time is axis 2 of `[1,C,T,F]`. v1
   (`_104602`) on the ANE: WER 30.8 / 30.6 / 31.2 (FLEURS / LS clean / LS other) vs 3.35 on LS other on the CPU.
   v2 (`_115151`, `SUB_LAYOUT = "ft"`): CPU LS other 3.35 (= legacy); its ANE compile + first load were not run
   (machine-wide ANE hang that day, see Bench/README.md).
3. int32 `length`: its cast is not an ANE op (runs outside the region) → fp16 `length`; Swift rounds odd counts up
   (identical masks, exact in fp16 above 2048).
4. v1 on the ANE (timing still valid, same graph size): warm load 22–54 ms (`aotCache`), encoder P50 25 ms (≤ 15 s),
   P95 62 ms, max 186 ms (30 s bucket); cold first load (ANE compiler cold) 11 min, CPU bridge 24 s.
5. The streaming window uses the same `[1,C,T,F]` subsampling mask: only ramp-up / final hops are padded, so it may
   be wrong there too (steady-state WER is fine) — check with a padded window before relying on it.

## v3: one shared ANE asset (2026-10-06, `split.py build ane …`, `out/parakeet_unified_en_v3/`)

`parakeet_unified_en_ane_pal6.aimodel`: `encoder_5s/15s/30s` + `encoder_stream_560ms` over one pal6 weight set (all
fixes: linears as 1×1 convs, constant chunk mask, blocked rel-shift, fp16 `length`, **time-last subsampling in the
streaming window too**) + `parakeet_unified_en_step_fp16.aimodel` (decoder/joint, CPU). `ParakeetEngine.Assets`
prefers `<base>_ane_<q>.aimodel` for offline and stream.

* Streaming window, 1-layer probe, padded ramp-up window (300 of 616 mel frames, LS-other), ANE vs CPU: `[1,C,T,F]`
  (v2 stream asset) corr min **−0.05** / mean 0.69 → time-last corr min **0.99996**. So the v2 stream asset was wrong
  on the first hops (and the final hop) of every stream.
* Offline compile: 4 ANE regions (all functions), `.aimodelc` 653 MB. First ANE load (cold ANE compiler):
  **ANELargeModelCompilerService ~22 min, state U for most of it** (the bench was killed at 10 min by the watchdog; the
  service finished on its own, no reboot). Afterwards warm loads: stream 0.35 s (aot), buckets 20–40 ms (aotCache).
* ANE vs CPU on real speech: stream 0.9995, 5 s 0.9998, 15 s 0.9992, 30 s 0.9994 (corr min over valid frames).

| | v2 (stream 501 + offline 553 + step 16 MB) | **v3 (576 MB incl. step)** |
|---|---|---|
| offline WER FLEURS-en / LS clean / LS other (100) | legacy 4.08 / 1.61 / 3.35 (GPU) | **4.13 / 1.56 / 3.35** (ANE) |
| offline encoder P50 / P95 | – | 25 / 58 ms |
| streaming 560 ms WER (100) | 5.89 / 2.26 / 4.46 | **5.94 / 2.26 / 4.22** |
| hop compute P50 / P95 | 14.4 / 15.9 ms | 13–17 / 14–31 ms |

Live captions (`soroka-bench asr-stream --volatile 0|1`, simulated real time, 160 ms feeds, 30-item subsets):
the stream now returns words with times (`push` → `StreamUpdate`) and a volatile tail (open word + greedy guess over the
lookahead frames from a copy of the decoder state). Word end → first shown P50 / P95: FLEURS 498 / 578 → **100 / 192 ms**,
LS clean 503 / 584 → **101 / 186 ms**; committed (a word commits when the next one starts) 742 / 1149–1388 ms;
flicker 55 → 56 (FLEURS), 42 → 54 (LS) rewritten words/min; committed-text WER unchanged (5.01 / 2.98).
Results: `Bench/results/parakeet_v3_1006/`.

## Open

* ~~Parakeet offline v2 on the ANE~~ → v3 above. ~~GigaAM linears behind `transpose`~~ → `pal6_v2`
  (gigaam/RESULTS_palettize.md «ANE re-check»).
