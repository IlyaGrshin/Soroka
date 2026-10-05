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
import sys
import time
from pathlib import Path

from common import OUT, SPECS, load_model
from export import DecoderFn, JointFn, build_asset, function_names, metadata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from palettize_pass import fingerprint, palettize_program  # noqa: E402

LINKS = ("frontend.json", "mel_filters.f32", "window.f32", "vocab.json", "model.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(SPECS), required=True)
    ap.add_argument("--variant", default="pal6", choices=("pal6", "pal8"))
    args = ap.parse_args()
    spec = SPECS[args.model]
    functions = function_names(spec, static=True)
    model = load_model(spec)
    skip = {fingerprint(p.detach().numpy()) for m in (DecoderFn(model), JointFn(model))
            for p in m.parameters() if p.dim() > 1}
    del model
    gc.collect()
    t0 = time.time()
    program = build_asset(spec, "fp16", functions)
    program = palettize_program(program, args.variant, skip, label=args.variant)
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
