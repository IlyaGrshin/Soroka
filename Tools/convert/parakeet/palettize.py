"""Palettized (k-means LUT, weights only) Parakeet assets for the Neural Engine.

    .venv/bin/python palettize.py --model unified|ultra [--variant pal6] [--no-dynamic]

Builds the fp16 program exactly like export.py (same functions, I/O and names), then applies the post-conversion
pass `coreai_opt.coreai_utils.palettize_weights` (6-bit LUT, per-grouped-channel, group 16) to the encoder weights.
The decoder/joint weights stay fp16 (tiny, accuracy-critical, CPU). Post-conversion is required: the torch-level
KMeansPalettizer puts the LUT behind reshapes and the M4 ANE compiler then rejects `dequantize_lut` (process abort
on the first ANE inference, see gigaam/RESULTS_palettize.md).

K-means runs once per unique weight (memoized by content), not once per function.

Writes out/<key>_<variant>/<stem>_<variant>.aimodel + symlinks to frontend.json, mel_filters.f32, window.f32,
vocab.json, model.json of out/<key>/ — so `soroka-bench asr --engine parakeet --model <that .aimodel>` works.
"""

from __future__ import annotations

import argparse
import gc
import os
import time

import numpy as np

from common import OUT, SPECS, load_model
from export import DecoderFn, JointFn, build_asset, function_names, metadata

LINKS = ("frontend.json", "mel_filters.f32", "window.f32", "vocab.json", "model.json")


def _fingerprint(a) -> int:
    return hash(np.sort(np.asarray(a, np.float16).ravel()).tobytes())


def palettize_program(program, variant: str, skip: set[int], cache_dir=None):
    """`cache_dir`: k-means results persisted per weight content (reused by later builds of other function sets)."""
    from coreai_opt.coreai_utils import CompressionGranularity as G, palettize_weights
    from coreai_opt.coreai_utils._coreai_imports import _get_constant_value_as_np_array
    from coreai_opt.coreai_utils.passes import weight_palettization as wp

    kw = {"pal6": dict(n_bits=6, granularity=G.PER_GROUPED_CHANNEL, group_size=16),
          "pal6c": dict(n_bits=6, granularity=G.PER_CHANNEL),  # per-output-channel LUT: compiles for the ANE (split.py)
          "pal8": dict(n_bits=8, granularity=G.PER_TENSOR)}[variant]
    orig_should, orig_compress = wp._should_compress_op, wp._blockwise_compress
    memo, stats = {}, {"skipped": 0, "hits": 0, "kmeans": 0}

    def should(op, *a):
        if not orig_should(op, *a):
            return False
        w = _get_constant_value_as_np_array(op)
        if _fingerprint(w) in skip:
            stats["skipped"] += 1
            return False
        # Not a learned weight (masks with -inf / -1e4, tables): palettizing these gave NaN outputs.
        wf = np.asarray(w, np.float32)
        if not np.isfinite(wf).all() or np.abs(wf).max() > 100:
            key = (w.shape, float(np.nanmax(np.abs(wf[np.isfinite(wf)]))) if np.isfinite(wf).any() else None,
                   int((~np.isfinite(wf)).sum()))
            if key not in stats.setdefault("non_weights", []):
                stats["non_weights"].append(key)
            return False
        return True

    def compress(weight, *a, **k):
        key = (weight.shape, weight.dtype.str, hash(weight.tobytes()), repr(a), repr(sorted(k.items())))
        disk = None
        if cache_dir is not None and key not in memo:
            import hashlib
            import pickle
            h = hashlib.sha256(weight.tobytes() + repr((weight.shape, weight.dtype.str, a,
                                                        sorted(k.items()))).encode()).hexdigest()
            disk = cache_dir / f"{h}.pkl"
            if disk.exists():
                memo[key] = pickle.loads(disk.read_bytes())
                stats["disk"] = stats.get("disk", 0) + 1
        if key in memo:
            stats["hits"] += 1
        else:
            stats["kmeans"] += 1
            res = orig_compress(weight, *a, **k)
            if res is not None and not np.isfinite(np.asarray(res.lut, np.float32)).all():
                # k-means produced NaN centroids (seen on Parakeet: whole encoder output NaN) -> keep fp16
                stats.setdefault("nan_lut", []).append((weight.shape, float(np.abs(weight).max()),
                                                        int(np.isnan(np.asarray(res.lut, np.float32)).sum())))
                res = None
            memo[key] = res
            if disk is not None:
                import pickle
                cache_dir.mkdir(parents=True, exist_ok=True)
                disk.write_bytes(pickle.dumps(res))
        return memo[key]

    t0 = time.time()
    wp._should_compress_op, wp._blockwise_compress = should, compress
    try:
        out = palettize_weights(program, None, **kw)
    finally:
        wp._should_compress_op, wp._blockwise_compress = orig_should, orig_compress
    print(f"  [{variant}] palettize_weights {kw} in {time.time() - t0:.0f}s; {stats}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(SPECS), required=True)
    ap.add_argument("--variant", default="pal6", choices=("pal6", "pal8"))
    args = ap.parse_args()
    spec = SPECS[args.model]
    functions = function_names(spec, static=True)
    model = load_model(spec)
    skip = {_fingerprint(p.detach().numpy()) for m in (DecoderFn(model), JointFn(model))
            for p in m.parameters() if p.dim() > 1}
    del model
    gc.collect()
    t0 = time.time()
    program = build_asset(spec, "fp16", functions)
    program = palettize_program(program, args.variant, skip)
    d = OUT / f"{spec.key}_{args.variant}"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{spec.stem}_{args.variant}.aimodel"
    if path.exists():  # never overwrite
        path = path.with_name(f"{path.stem}_{time.strftime('%H%M%S')}.aimodel")
    m = metadata(spec, "fp16")
    m.model_description = m.model_description.replace("(fp16)", f"({args.variant} encoder weights, fp16 activations)")
    program.save_asset(path, m)
    for name in LINKS:
        if not (d / name).exists():
            os.symlink(os.path.relpath(OUT / spec.key / name, d), d / name)
    print(f"[{spec.key}/{args.variant}] saved {path} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
