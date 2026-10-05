"""Post-conversion k-means LUT palettization of a Core AI program (weights only), shared by the converters.

Import from a converter script (same pattern as nemotron_diar/parity.py → diarization/coreai_rt.py):

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
    from palettize_pass import fingerprint, palettize_program
"""

from __future__ import annotations

import time

import numpy as np


def fingerprint(a) -> int:
    """Layout-independent identity of a weight tensor (the converter may transpose/reshape it)."""
    return hash(np.sort(np.asarray(a, np.float16).ravel()).tobytes())


def lut_kwargs(variant: str) -> dict:
    """`palettize_weights` arguments of a variant: pal6/pal4g = 6/4-bit per-grouped-channel (group 16),
    pal8/pal4 = 8/4-bit per-tensor."""
    from coreai_opt.coreai_utils import CompressionGranularity as G

    return {"pal6": dict(n_bits=6, granularity=G.PER_GROUPED_CHANNEL, group_size=16),
            "pal4g": dict(n_bits=4, granularity=G.PER_GROUPED_CHANNEL, group_size=16),
            "pal8": dict(n_bits=8, granularity=G.PER_TENSOR),
            "pal4": dict(n_bits=4, granularity=G.PER_TENSOR)}[variant]


def palettize_program(program, variant: str, skip: set[int], label: str | None = None):
    """`coreai_opt.coreai_utils.palettize_weights` with memoized k-means (once per unique weight, not per function)
    and guards: weights whose `fingerprint` is in `skip`, non-weights (non-finite or |w| > 100: masks, tables) and
    LUTs with NaN centroids stay fp16. `label` prefixes the log line ("[label] ")."""
    from coreai_opt.coreai_utils import palettize_weights
    from coreai_opt.coreai_utils._coreai_imports import _get_constant_value_as_np_array
    from coreai_opt.coreai_utils.passes import weight_palettization as wp

    kw = lut_kwargs(variant)
    orig_should, orig_compress = wp._should_compress_op, wp._blockwise_compress
    memo, stats = {}, {"skipped": 0, "hits": 0, "kmeans": 0}

    def should(op, *a):
        if not orig_should(op, *a):
            return False
        w = _get_constant_value_as_np_array(op)
        if fingerprint(w) in skip:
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
        return memo[key]

    t0 = time.time()
    wp._should_compress_op, wp._blockwise_compress = should, compress
    try:
        out = palettize_weights(program, None, **kw)
    finally:
        wp._should_compress_op, wp._blockwise_compress = orig_should, orig_compress
    prefix = f"[{label}] " if label else ""
    print(f"  {prefix}palettize_weights {kw} in {time.time() - t0:.0f}s; {stats}", flush=True)
    return out
