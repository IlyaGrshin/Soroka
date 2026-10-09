"""Nemotron 3 Diarization streaming step -> Core ML: the shipped diarization model of the `core` pack (promoted from
../coreml_probe, 2026-10-09).

    uv run export.py                       # very_low (0.64 s, the shipped config) -> out/nemotron_diar_very_low_pal6.mlmodelc
    uv run export.py --config low          # the 1.04 s fallback of routing.json (dev links only, not in a pack)
    uv run export.py --only aux            # just the front-end constants (seconds; no conversion)

Outputs (out/, gitignored) = models/nemotron_diar/ of the pack: nemotron_diar_<config>_pal6.mlmodelc (+ .mlpackage) and
the arrays the Swift NemotronDiarizer loads next to it (nd_model.front_end_constants, float32 LE): window.f32 [400],
mel_filters.f32 [128, 257], pre_encode.f32 [512, 1024], silence.f32 [512]. Source weights come from the main checkout
(../common.py `OUT`: nemo_unpacked/model_weights.ckpt, also from a worktree).

Graph = the shipped one (first built for the Core AI runtime, removed in 0.2.5; RESULTS.md): ../nd_model.StepANE
(ml-ane-transformers layout [1, C, 1, S], linears as 1x1 conv, per-head einsum attention, RoPE rotate-half as a grouped
1x1 conv, LayerNorm by hand), static N = cache + fifo + chunk + rc.
IO: embeds fp16 [1, N, 512], mask fp16 [1, N] -> probs fp16 [1, 8N, 8]. Opset macOS 15, compiled for macOS 26.0.
pal6 = palettize_weights after conversion with the settings of the shipped (formerly Core AI) asset (k-means 6 bit,
per_grouped_channel, group 16, threshold 1024) and its guards: RoPE tables, the rotate-half kernel and the proj / hidden
/ spk weights stay fp16; weights with non-finite values or |w| > 100 and LUTs with NaN centroids are skipped. Like the
shipped asset, the weights its k-means could not cluster stay fp16 (`kept_fp16_like_shipped`: kmeans1d rounding overflows
for |w| > 6.5504; 4 FF2 matrices; coremltools' k-means would palettize them: 77.9 MB, fp32 agreement 99.81 vs 99.84 % of
frames, coreml_probe/RESULTS.md). K-means results are memoized in out/kmeans_memo.pkl: the first run takes ~4 min,
later runs (other configs: the same weights) seconds.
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
from nd_model import Step, StepANE, front_end_constants, load_state  # noqa: E402

import kmeans_memo  # noqa: E402

OUT = HERE / "out"
KMEANS1D_FP16_LIMIT = 65504 / 1e4  # the shipped asset's kmeans1d overflows from here on (that weight stayed fp16)


def fingerprint(a) -> str:
    return hashlib.sha1(np.sort(np.asarray(a, np.float16).ravel()).tobytes()).hexdigest()


def kept_fp16_like_shipped(data) -> bool:
    """True for a weight the shipped asset keeps in fp16. Its palettizer (coreai_opt, the Core AI toolchain until 0.2.5)
    clusters a 16-channel group with kmeans1d when it has >= 10 000 fp16 values, and its rounding (w * 1e4 in fp16)
    overflows for |w| > 6.5504, which gave a non-finite LUT that the export rejected. Smaller groups went through
    sklearn without that rounding. Kept so a re-export reproduces the shipped weights."""
    w = np.asarray(data, np.float32)
    return w.size // max(1, w.shape[0]) * 16 >= 10_000 and float(np.abs(w).max()) >= KMEANS1D_FP16_LIMIT


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def pal6(m, skip: set[str]):
    orig = _qp.palettize_weights.blockwise_compress
    stats = {"lut": 0, "skipped_fp16": 0, "non_weights": 0, "nan_lut": 0, "fp16_like_shipped": 0}

    def compress(data, mode, nbits, block_sizes, *a, **kw):
        if fingerprint(data) in skip:
            stats["skipped_fp16"] += 1
            return None
        f = np.asarray(data, np.float32)
        if not np.isfinite(f).all() or np.abs(f).max() > 100:
            stats["non_weights"] += 1
            return None
        if kept_fp16_like_shipped(data):
            stats["fp16_like_shipped"] += 1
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
        kmeans_memo.save()
    print(f"  pal6: {stats}", flush=True)
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="very_low", choices=("very_low", "low", "ultra_low", "offline"))
    ap.add_argument("--only", choices=["aux"])
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    sd = load_state(ND_OUT / "nemo_unpacked" / "model_weights.ckpt")
    for k, v in front_end_constants(sd).items():
        np.ascontiguousarray(v, dtype="<f4").tofile(OUT / f"{k}.f32")
    print("aux: window.f32, mel_filters.f32, pre_encode.f32, silence.f32", flush=True)
    if args.only == "aux":
        return
    kmeans_memo.install(OUT / "kmeans_memo.pkl")
    n = static_len(args.config)
    step = Step(sd, n, layers=31, rope="matmul").eval()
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
    skip = {fingerprint(t.numpy()) for t in (step.cos, step.sin, step.rot) + tuple(module.buffers())}
    skip |= {fingerprint(p.detach().numpy()) for p in (module.proj_w, module.hid_w, module.spk_w)}
    t0 = time.time()
    m, stats = pal6(m, skip)
    print(f"palettized in {time.time() - t0:.0f}s", flush=True)
    m.short_description = (f"Nemotron 3 Diarization streaming step ({args.config}, N={n}, pal6). "
                           f"main(embeds[1,{n},512], mask[1,{n}]) -> probs[1,{8 * n},8]")
    m.license = "OpenMDW-1.1 (NVIDIA Nemotron 3 Diarization)"
    stem = f"nemotron_diar_{args.config}_pal6"
    pkg, mlc = OUT / f"{stem}.mlpackage", OUT / f"{stem}.mlmodelc"
    subprocess.run(["rm", "-rf", str(pkg), str(mlc)], check=True)
    m.save(str(pkg))
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(OUT), "--platform", "macOS",
                    "--deployment-target", "26.0"], check=True, capture_output=True)
    sizes_path = OUT / "sizes.json"
    sizes = json.loads(sizes_path.read_text()) if sizes_path.exists() else {}
    sizes[stem] = {"mlpackage": du(pkg), "mlmodelc": du(mlc), "pal6": stats}
    sizes_path.write_text(json.dumps(sizes, indent=1) + "\n")
    print(f"{stem}: mlpackage {du(pkg) / 1e6:.1f} MB, mlmodelc {du(mlc) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
