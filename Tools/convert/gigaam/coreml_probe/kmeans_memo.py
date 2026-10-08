"""K-means results of coremltools' palettize_weights, memoized per weight content and persisted on disk.

`install(path)` wraps `palettize_weights.blockwise_compress`: the same weight (bytes, shape, settings) is clustered once
per process, and `save()` writes every result to `path` so later runs (other buckets / functions of the same model) skip
the k-means (~11 min for the GigaAM encoder). Values are stored as plain numpy arrays (LutParams' indices use
coremltools' uintN numpy dtypes, which do not pickle). The file is our own cache, written by this module only.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
from coremltools.converters.mil.mil import types
from coremltools.optimize import _utils as optimize_utils
from coremltools.optimize.coreml import _quantization_passes as _qp

_orig = _qp.palettize_weights.blockwise_compress
_memo: dict = {}
_path: Path | None = None
_saved = 0


def _key(data, mode, nbits, block_sizes, a, kw):
    return (hashlib.sha1(np.ascontiguousarray(data).tobytes()).hexdigest(), tuple(data.shape), str(data.dtype), mode,
            nbits, tuple(block_sizes), repr(a), repr(sorted((k, v) for k, v in kw.items() if k != "num_kmeans_workers")))


def _compress(data, mode, nbits, block_sizes, *a, **kw):
    k = _key(data, mode, nbits, block_sizes, a, kw)
    if k not in _memo:
        r = _orig(data, mode, nbits, block_sizes, *a, **kw)
        _memo[k] = None if r is None else (np.asarray(r.indices).astype(np.uint8), np.asarray(r.lut), r.vector_axis)
    v = _memo[k]
    if v is None:
        return None
    idx, lut, axis = v
    return optimize_utils.LutParams(idx.astype(types.nptype_from_builtin(types.string_to_builtin(f"uint{nbits}"))),
                                    lut, axis)


def install(path: Path) -> None:
    global _path, _saved
    _path = path
    if path.exists():
        _memo.update(pickle.loads(path.read_bytes()))  # our own cache file (see module docstring)
    _saved = len(_memo)
    _qp.palettize_weights.blockwise_compress = staticmethod(_compress)


def save() -> None:
    global _saved
    if _path is not None and len(_memo) != _saved:
        _path.parent.mkdir(parents=True, exist_ok=True)
        _path.write_bytes(pickle.dumps(_memo))
        _saved = len(_memo)
