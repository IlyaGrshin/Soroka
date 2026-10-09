"""Probe: Nemotron 3 Diarization streaming step (graph of the then shipped Core AI asset, very_low pal6) -> Core ML.

    uv run export.py --layers 2 --variant fp16            # small graph first (ANE compile check)
    uv run export.py --variant pal6                        # -> out/nd_very_low_pal6.mlpackage + .mlmodelc

Graph = ../nd_model.StepANE (ml-ane-transformers layout: [1, C, 1, S], linears as 1x1 conv, per-head einsum attention
with keys on axis 1, RoPE rotate-half as a grouped 1x1 conv, LayerNorm by hand), static N = 264 + 264 + 6 + 2 = 536
(`very_low`, 0.64 s). IO = that asset's: embeds fp16 [1, N, 512], mask fp16 [1, N] -> probs fp16 [1, 8N, 8].
pal6 = coremltools palettize_weights after conversion (k-means 6 bit, per_grouped_channel, group 16, threshold 1024),
with the guards of the Core AI exporter (removed in 0.2.5): RoPE tables, rotate-half kernel, proj / hidden / spk
weights stay fp16; weights with non-finite values or |w| > 100 and LUTs with NaN centroids are skipped (kept fp16).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import coremltools as ct  # noqa: E402
import coremltools.optimize.coreml as cto  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from coremltools.optimize.coreml import _quantization_passes as _qp  # noqa: E402
from common import OUT as ND_OUT, static_len  # noqa: E402
from nd_model import Step, StepANE, load_state  # noqa: E402

OUT = HERE / "out"


def fingerprint(a) -> str:
    return hashlib.sha1(np.sort(np.asarray(a, np.float16).ravel()).tobytes()).hexdigest()


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def pal6(m, skip: set[str]):
    orig = _qp.palettize_weights.blockwise_compress
    stats = {"lut": 0, "skipped_fp16": 0, "non_weights": 0, "nan_lut": 0}

    def compress(data, mode, nbits, block_sizes, *a, **kw):
        if fingerprint(data) in skip:
            stats["skipped_fp16"] += 1
            return None
        f = np.asarray(data, np.float32)
        if not np.isfinite(f).all() or np.abs(f).max() > 100:
            stats["non_weights"] += 1
            return None
        res = orig(data, mode, nbits, block_sizes, *a, **kw)
        if res is not None and not np.isfinite(np.asarray(res.lut, np.float32)).all():
            stats["nan_lut"] += 1
            return None
        stats["lut"] += res is not None
        return res

    _qp.palettize_weights.blockwise_compress = staticmethod(compress)
    try:
        g = cto.OpPalettizerConfig(mode="kmeans", nbits=6, granularity="per_grouped_channel", group_size=16,
                                   weight_threshold=1024)
        out = cto.palettize_weights(m, cto.OptimizationConfig(global_config=g))
    finally:
        _qp.palettize_weights.blockwise_compress = staticmethod(orig)
    print(f"  pal6: {stats}", flush=True)
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="very_low")
    ap.add_argument("--layers", type=int, default=31)
    ap.add_argument("--variant", default="pal6", choices=("fp16", "pal6"))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    n = static_len(args.config)
    sd = load_state(ND_OUT / "nemo_unpacked" / "model_weights.ckpt")
    step = Step(sd, n, layers=args.layers, rope="matmul").eval()
    module = StepANE(step).eval()
    t0 = time.time()
    with torch.no_grad():
        traced = torch.jit.trace(module, (torch.randn(1, n, 512), torch.ones(1, n)), check_trace=False)
    m = ct.convert(traced,
                   inputs=[ct.TensorType("embeds", shape=(1, n, 512), dtype=np.float16),
                           ct.TensorType("mask", shape=(1, n), dtype=np.float16)],
                   outputs=[ct.TensorType("probs", dtype=np.float16)],
                   convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16)
    print(f"converted in {time.time() - t0:.0f}s", flush=True)
    stats = {}
    if args.variant == "pal6":
        skip = {fingerprint(t.numpy()) for t in (step.cos, step.sin, step.rot) + tuple(module.buffers())}
        skip |= {fingerprint(p.detach().numpy()) for p in (module.proj_w, module.hid_w, module.spk_w)}
        t0 = time.time()
        m, stats = pal6(m, skip)
        print(f"palettized in {time.time() - t0:.0f}s", flush=True)
    stem = f"nd_{args.config}_{args.variant}" + ("" if args.layers == 31 else f"_{args.layers}l")
    pkg = OUT / f"{stem}.mlpackage"
    subprocess.run(["rm", "-rf", str(pkg), str(OUT / f"{stem}.mlmodelc")], check=True)
    m.save(str(pkg))
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(OUT)], check=True, capture_output=True)
    ops: dict[str, int] = {}
    for fn in m._mil_program.functions.values():
        for op in fn.operations:
            ops[op.op_type] = ops.get(op.op_type, 0) + 1
    info = {"mlpackage": du(pkg), "mlmodelc": du(OUT / f"{stem}.mlmodelc"), "ops": ops, "pal6": stats}
    sizes = OUT / "sizes.json"
    all_sizes = json.loads(sizes.read_text()) if sizes.exists() else {}
    all_sizes[stem] = info
    sizes.write_text(json.dumps(all_sizes, indent=1) + "\n")
    print(f"{stem}: mlpackage {info['mlpackage'] / 1e6:.1f} MB; ops {ops}", flush=True)


if __name__ == "__main__":
    main()
