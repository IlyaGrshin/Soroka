"""Parakeet Unified EN for the Neural Engine, split per use, 6-bit LUT encoder weights (see RESULTS_split.md).

    # shipped (v3): one ANE asset, offline buckets + streaming window, one weight set -> ~555 MB
    .venv/bin/python split.py build ane encoder_5s,encoder_15s,encoder_30s,encoder_stream_560ms
    .venv/bin/python split.py build step decoder,joint --fp16            # decoder + joint (CPU)  -> 16 MB
    # v2 (superseded): per-use assets
    .venv/bin/python split.py build stream encoder_stream_560ms          # live captions (ANE)    -> 501 MB
    .venv/bin/python split.py build offline encoder_5s,encoder_15s,encoder_30s   # dictation / post-call (ANE) -> ~550 MB
    .venv/bin/python split.py ir <name> <fn,...>                          # IR census only (no save)
    options: --variant pal6|pal6c|pal8 (default pal6 = 6-bit LUT, per-grouped-channel g16), --suffix X

Writes out/parakeet_unified_en_v3/parakeet_unified_en_<name>_<variant>.aimodel (never overwrites) + front-end symlinks
(PARAKEET_SPLIT_DIR=<dir name> for another directory under out/).
Run each build in its own process. PARAKEET_CACHE / PARAKEET_OUT point a worktree at the main checkout's data.

Differences from palettize.py (whose 10-function asset never ran on the ANE — GPU fallback, 9.6 GB .aimodelc, ~25 s
load on every launch):
  * encoder linears are 1x1 convs (fastconformer.LinearConv): a LUT weight behind nn.Linear's transpose is
    miscomputed on the ANE and, from ~4 layers, makes the ANE compiler fail;
  * the static streaming window's chunk mask is a precomputed constant (no floor/divide index math in the graph:
    from Swift that math gave wrong attention masks on the ANE);
  * one function per asset for the streaming window, so captions load only what they use;
  * offline buckets: the Transformer-XL relative shift is done in row blocks for T > ~90 encoder frames
    (fastconformer.rel_shift; the flattened [T*(2T-1)] reshape made the ANE compiler fail from the 15 s bucket on),
    and their `length` input is fp16 (an int32 input's cast is not an ANE op). Weights are shared by the 3 functions.
    The subsampling runs time-last ([1, C, F, T], fastconformer.SUB_LAYOUT = "ft"): in the [1, C, T, F] layout the
    ANE applied the time pad mask (x * mask[None, None, :, None]) to the wrong frames (WER 31 % vs 3.35 % on the CPU).
K-means results are cached on disk per weight content (.cache/kmeans/<variant>/).
"""

from __future__ import annotations

import gc
import os
import sys
import time
from collections import Counter

from common import CACHE, OUT, SPECS, load_model
import export
from export import DecoderFn, JointFn, build_asset, metadata
from palettize import LINKS, _fingerprint, palettize_program

DEST = OUT / os.environ.get("PARAKEET_SPLIT_DIR", "parakeet_unified_en_v3")
KMEANS = CACHE / "kmeans"


def ir_census(program) -> dict:
    """Constants / LUT ops per graph and what consumes the dequantized weights."""
    users, graphs, consts = Counter(), Counter(), Counter()

    def walk(op):
        o = op.operation if hasattr(op, "operation") else op
        name = o.name
        if name == "coreai.lut_to_dense":
            for u in o.result.uses:
                users[u.owner.name] += 1
        if name == "coreai.constant":
            consts["n"] += 1
        if name == "coreai.graph":
            graphs["n"] += 1
        return __import__("coreai_opt.coreai_utils._coreai_imports", fromlist=["WalkResult"]).WalkResult.ADVANCE

    program._module._mlir_module.operation.walk(walk)
    return {"graphs": dict(graphs), "constants": consts["n"], "lut_users": dict(users)}


def main():
    cmd, name, fns = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    fp16 = "--fp16" in sys.argv
    variant = "fp16" if fp16 else (sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else "pal6")
    spec = SPECS["unified"]
    if any(export.static_frames(f) for f in fns):  # offline buckets and streaming windows (both take `length`)
        import torch
        export.LENGTH_DTYPE = torch.float32  # fp16 `length` input: stays inside the ANE region
        import fastconformer
        # Time-last subsampling: in [1, C, T, F] the ANE applied the pad mask to the wrong frames — offline buckets
        # (WER 31 %) and the streaming window's padded ramp-up / final hops (1-layer probe: corr −0.05 → 0.99996).
        fastconformer.SUB_LAYOUT = "ft"
    t0 = time.time()
    program = build_asset(spec, "fp16", fns, conv_linears=not fp16, const_mask=True)
    if not fp16:
        model = load_model(spec)
        skip = {_fingerprint(p.detach().numpy()) for m in (DecoderFn(model), JointFn(model))
                for p in m.parameters() if p.dim() > 1}
        del model
        gc.collect()
        program = palettize_program(program, variant, skip, cache_dir=KMEANS / variant)
    print("IR:", ir_census(program), flush=True)
    if cmd == "ir":
        return
    DEST.mkdir(parents=True, exist_ok=True)
    suffix = sys.argv[sys.argv.index("--suffix") + 1] if "--suffix" in sys.argv else ""
    path = DEST / f"{spec.stem}_{name}{suffix}_{variant}.aimodel"
    if path.exists():  # never overwrite
        path = path.with_name(f"{path.stem}_{time.strftime('%H%M%S')}.aimodel")
    m = metadata(spec, "fp16")
    m.model_description = (f"{spec.repo} FastConformer RNN-T, functions: {', '.join(fns)} "
                           f"({'fp16' if fp16 else variant + ' LUT encoder weights, fp16 activations'}). "
                           "See model.json / frontend.json next to the asset.")
    program.save_asset(path, m)
    for link in LINKS:
        if not (DEST / link).exists():
            os.symlink(os.path.relpath(OUT / spec.key / link, DEST), DEST / link)
    print(f"[{name}] saved {path} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
