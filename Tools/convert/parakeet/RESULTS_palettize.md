# Parakeet Unified EN: 6-bit palettization (partial)

> **0.2.5:** the Core AI exporter (`.aimodel`, coreai-torch / coreai-opt) was removed; the model ships as Core ML only (`coreml/export.py`, see `../README.md`). Numbers and commands below that concern `.aimodel` are historical; scripts they name may no longer exist.

> **Superseded by RESULTS_split.md:** this asset never ran on the ANE (the ANE compile fails → GPU fallback); the
> "ANE" latencies below are GPU latencies.

Method and rationale: see `../gigaam/RESULTS_palettize.md` (post-conversion `palettize_weights`, 6-bit LUT,
per-grouped-channel, group 16; torch-level KMeansPalettizer aborts on the M4 ANE). Script: `palettize.py`.

```sh
cd Tools/convert/parakeet && .venv/bin/python palettize.py --model unified --variant pal6   # ~8 min
```

All functions of the fp16 asset are kept (dynamic `encoder`, `encoder_5s/15s/30s`, `encoder_stream*`, `decoder`,
`joint`); decoder/joint weights stay fp16. K-means is memoized per unique weight (316 k-means runs, 2051 cache
hits across the 11 functions).

## Results

| asset | size | encoder_5s ANE (Python probe) | encoder_5s CPU | mean\|Δ\| vs fp16 ANE |
|---|---|---|---|---|
| `parakeet_unified_en_fp16.aimodel` | 1.2 GB | 36.7 ms | – | – |
| `parakeet_unified_en_pal6.aimodel` | **544 MB** | 37.6 ms | 41.9 ms | 0.011 (max 0.11), no NaN |

- **Pitfall found:** with plain `palettize_weights` (464 MB) the whole encoder output was NaN on CPU *and* ANE
  (bench WER 100 %, empty hypotheses). Cause: k-means returned NaN centroids for 15 weights
  (one 1024×1024 pointwise conv, FF linears 4096×1024 / 1024×4096; the pass reports |w|max = inf for them).
  `palettize.py` now checks every LUT and keeps such weights fp16 → 544 MB. GigaAM had no such weights.
- **WER not measured:** the bench's first ANE specialization of the fixed asset died with
  `LLVM ERROR: IO failure on output stream: No space left on device` (disk/TMPDIR was full because of
  concurrent jobs; same failure as the original fp16 Unified ANE run). Not retried.
  The broken 464 MB build ran through the bench on ANE without crash (encoder P50 91.8 ms, same as fp16 on the
  100-item EN subsets), so ANE placement works; accuracy still needs the EN run:
  `soroka-bench asr --engine parakeet --model Tools/convert/parakeet/out/parakeet_unified_en_pal6/parakeet_unified_en_pal6.aimodel --compute ane --manifest Bench/manifests/fleurs_en_test_100.jsonl`
  (fp16 on the same subsets: FLEURS-en 3.99, LS clean 1.61, LS other 3.29).
- Parakeet Ultra: not done.

Files: `out/parakeet_unified_en_pal6/` (544 MB asset + symlinks), `out/palettize_logs/`.

## WER (measured after disk cleanup, 2026-10-05 19:15)

`soroka-bench asr --engine parakeet --compute ane`, 100-item EN subsets, same items as the fp16 run:

| asset | FLEURS-en | LS clean | LS other | encoder P50 |
|---|---|---|---|---|
| fp16 (1.2 GB) | 3.99 | 1.61 | 3.29 | 91.8 ms |
| **pal6 (544 MB)** | 4.08 (+0.09) | 1.61 (0.00) | 3.35 (+0.06) | 91.8–92.7 ms |

→ passes (ΔWER ≤ 0.2 pp, same ANE latency). Note: the engine reports quantization "unknown" for this file name.
