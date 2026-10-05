"""Which masking formulation lets the static e2e_rnnt encoder run on the Neural Engine?

    uv run gigaam/ane_probe_rnnt.py build            # writes out/e2e_rnnt/probe/probe_<mode>.aimodel
    uv run gigaam/ane_probe_rnnt.py run <mode> <unit> # one subprocess per (asset, unit); ANE once per asset

Each probe asset holds one function `encoder_5s` (fp16, [1,64,499]):
  nomask  - no padding mask (like e2e_ctc's static buckets)
  length  - `length` int32 [1], mask from an int32 compare, strided masks for T/2, T/4
  valid   - `valid` float16 [1,1,499] mel-frame mask input (1 valid / 0 pad), strided masks
ANE vs GPU/CPU fallback is judged from latency (e2e_ctc 5 s: ANE 8 ms, GPU 24 ms, CPU 29 ms) and the
numeric signature.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

import common
from rnnt_common import BUCKETS, OUT, Encoder, encoder_frames, load_asr

PROBE = OUT / "probe"
TB = BUCKETS["encoder_5s"]
MODES = ("nomask", "length", "valid")


class Fn(nn.Module):
    def __init__(self, enc, mode):
        super().__init__()
        self.enc, self.mode = enc, mode

    def forward(self, features, extra=None):
        if self.mode == "nomask":
            return self.enc(features)
        if self.mode == "length":
            return self.enc(features, length=extra)
        return self.enc(features, valid=extra)


def build():
    from coreai_opt.casting import cast_fp32_to_fp16
    from coreai_torch import TorchConverter, get_decomp_table
    from export_rnnt import metadata
    PROBE.mkdir(parents=True, exist_ok=True)
    asr, _ = load_asr()
    enc = Encoder(asr).eval()
    for mode in MODES:
        x = torch.randn(1, 64, TB)
        args = {"nomask": (x,), "length": (x, torch.tensor([400], dtype=torch.int32)),
                "valid": (x, (torch.arange(TB) < 400).float()[None, None])}[mode]
        names = {"nomask": ["features"], "length": ["features", "length"], "valid": ["features", "valid"]}[mode]
        with torch.no_grad():
            ep = torch.export.export(Fn(enc, mode).eval(), args)
        ep = cast_fp32_to_fp16(ep.run_decompositions(get_decomp_table()))
        prog = (TorchConverter(mode=TorchConverter.Mode.RELEASE)
                .add_exported_program(ep, input_names=names, output_names=["encoded"], entrypoint_name="encoder_5s")
                .to_coreai())
        path = PROBE / f"probe_{mode}.aimodel"
        if path.exists():
            path = path.with_name(f"probe_{mode}_{time.strftime('%H%M%S')}.aimodel")
        prog.save_asset(path, metadata("fp16 probe"))
        print("saved", path.name, flush=True)
    # torch reference on a real ~3.5 s clip (padded into the 5 s bucket)
    import soundfile as sf
    audio, _ = sf.read(common.ROOT.parents[2] / "Bench/data/tts/ru_04.wav", dtype="float32")
    feats = common.log_mel(audio, *common.load_frontend_arrays())
    with torch.no_grad():
        ref = enc(torch.from_numpy(feats)[None])[0].numpy()
    np.save(PROBE / "feats.npy", feats)
    np.save(PROBE / "ref.npy", ref)


def run(mode: str, unit: str):
    import asyncio
    from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions
    opts = (SpecializationOptions.cpu_only() if unit == "cpu" else
            SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))
    loop = asyncio.new_event_loop()
    t0 = time.perf_counter()
    model = loop.run_until_complete(AIModel.load(str(PROBE / f"probe_{mode}.aimodel"), specialization_options=opts))
    fn = model.load_function("encoder_5s")
    load_s = time.perf_counter() - t0
    d = fn.desc
    desc = {i: (str(d.input_descriptor(i).dtype), list(d.input_descriptor(i).shape)) for i in d.input_names}
    feats = np.load(PROBE / "feats.npy")
    ref = np.load(PROBE / "ref.npy")
    n = feats.shape[1]
    x = np.zeros((1, 64, TB), np.float16)
    x[0, :, :n] = feats
    inputs = {"features": x}
    if mode == "length":
        inputs["length"] = np.array([n], np.int32)
    if mode == "valid":
        inputs["valid"] = (np.arange(TB) < n).astype(np.float16)[None, None]
    for k, a in inputs.items():  # validate against the descriptor
        dt, shape = desc[k]
        assert np.dtype(dt) == a.dtype and list(a.shape) == shape, (k, a.dtype, a.shape, desc[k])
    assert set(inputs) == set(desc)
    arrs = {k: NDArray(np.ascontiguousarray(v)) for k, v in inputs.items()}

    def call():
        return loop.run_until_complete(fn(arrs))["encoded"].numpy()

    out = call()[0, :, : encoder_frames(n)].astype(np.float32)
    for _ in range(3):
        call()
    ts = []
    for _ in range(20):
        t = time.perf_counter()
        call()
        ts.append(time.perf_counter() - t)
    diff = np.abs(out - ref)
    print(json.dumps({"mode": mode, "unit": unit, "load_s": round(load_s, 1),
                      "median_ms": round(statistics.median(ts) * 1000, 2),
                      "max_diff": float(diff.max()), "mean_diff": float(diff.mean())}))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:  # all: each (mode, unit) in its own subprocess, ANE once per asset
        for mode in MODES:
            for unit in ("cpu", "ane"):
                p = subprocess.run([sys.executable, __file__, "run", mode, unit], capture_output=True, text=True)
                line = [l for l in p.stdout.splitlines() if l.startswith("{")]
                print(line[-1] if line else f"{mode}/{unit}: exit {p.returncode}\n" +
                      "\n".join(p.stderr.strip().splitlines()[-6:]), flush=True)
