"""Bisect why the static offline buckets (encoder_5s/15s/30s) do not compile for the Neural Engine.

    .venv/bin/python probe_offline.py <out_dir> --layers N [--fp16] [--mask floor|cmp|full|none] [--frames 500]
                     [--layout tf|ft] [--parts sub,key,conv] [--length-f16] [--stream 560ms]

Builds one truncated `encoder_<frames>` function (features [1,128,F] + length [1]) and saves it to <out_dir>/probe.aimodel;
compile it with `xcrun coreai-build compile … --preferred-compute neural-engine --architecture h16g` in a separate
process and look for `ANECCompileOffline() failed` / `binary_0.llir.bundle`.
mask: floor = the original length masks (floor((n-1)/2)+1 chains, key bias [1,1,1,T]); cmp = comparisons only
(frame i valid after k stride-2 stages iff i·2^k < length); full = cmp with the key bias expanded to [1,1,T,T];
none = no length masking at all (wrong for padded input; compile reference only).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

import common
import export
import fastconformer
from palettize import _fingerprint, palettize_program
from split import KMEANS


def main():
    out = Path(sys.argv[1])
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
    layers, mask, frames = int(arg("--layers", "24")), arg("--mask", "floor"), int(arg("--frames", "500"))
    fp16 = "--fp16" in sys.argv
    fastconformer.LENGTH_MASK = mask
    fastconformer.SUB_LAYOUT = arg("--layout", "tf")
    fastconformer.LENGTH_PARTS =set(arg("--parts", "sub,key,conv").split(","))
    if "--length-f16" in sys.argv:
        export.LENGTH_DTYPE = torch.float32
    orig = common.load_model

    def load(spec):
        m = orig(spec)
        m.encoder.layers = m.encoder.layers[:layers]
        return m

    export.load_model = load
    stream = arg("--stream", None)  # e.g. 560ms: the static streaming window (constant chunk mask) instead of a bucket
    if stream:
        name = f"encoder_stream_{stream}"
        export.OFFLINE_BUCKETS = {}
    else:
        name = f"encoder_{frames}"
        export.OFFLINE_BUCKETS = {name: frames}
    spec = common.SPECS["unified"]
    t0 = time.time()
    program = export.build_asset(spec, "fp16", [name], conv_linears=True, const_mask=True)
    if not fp16:
        model = orig(spec)
        skip = {_fingerprint(p.detach().numpy()) for m in (export.DecoderFn(model), export.JointFn(model))
                for p in m.parameters() if p.dim() > 1}
        del model
        program = palettize_program(program, "pal6", skip, cache_dir=KMEANS / "pal6")
    out.mkdir(parents=True, exist_ok=True)
    program.save_asset(out / "probe.aimodel", export.metadata(spec, "fp16"))
    print(f"saved {out / 'probe.aimodel'} layers={layers} mask={mask} fp16={fp16} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
