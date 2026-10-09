"""Parakeet Unified EN v3 -> Core ML: the shipped models of the `en` pack (promoted from ../coreml_probe, 2026-10-09).

    uv run export.py                 # aux files + step + encoder (4 functions, pal6, one weight set) -> out/
    uv run export.py --only aux      # just the files next to the models (seconds; no conversion)
    uv run export.py --only step     # just the decoder/joint step (seconds)

From a worktree: PARAKEET_CACHE=<main checkout>/Tools/convert/parakeet/.cache (the HF checkpoint). Copy
../coreml_probe/out/kmeans_memo.pkl to out/ to reuse the probe's clusters (same weights, same settings: the encoder then
exports in ~3 min instead of ~45).

Outputs (out/, gitignored) = models/parakeet_unified_en/ of the pack:
    parakeet_unified_en_ane_pal6.mlmodelc   encoder_5s/15s/30s: features fp16 [1,128,500|1500|3000], length fp16 [1]
                                            -> encoded fp16 [1,640,T'];  encoder_stream_560ms: features [1,128,616]
                                            (the [left 70 | chunk 2 | right 5] window) -> [1,640,77]; one pal6 weight set
    parakeet_unified_en_step_fp16.mlmodelc  decoder: token int32 [1,1], h/c fp16 [2,1,640] -> decoder_out [1,640], h_out,
                                            c_out;  joint: encoder_frame, decoder_out fp16 [1,640] -> token_logits [1,1025]
    mel_filters.f32, window.f32, vocab.json, frontend.json   (../model_fns.write_aux; = the tracked
                                            ../out/parakeet_unified_en/ copies)
Opset macOS 15, compiled for macOS 26.0.

Graph = the shipped v3 graph (first built for the Core AI runtime, removed in 0.2.5; all its ANE fixes,
../RESULTS_split.md): encoder linears and the joint's encoder projection as 1x1 convs, time-last subsampling, the
relative shift in row blocks (rel_shift gets int(t): under torch.jit.trace `x.shape[1]` is a traced value and the
flat [T*(2T-1)] shift fails the ANE compiler from 15 s on), the streaming window's chunk mask as a constant, `length`
fp16. No encoder cache state: the window recomputes its 5.6 s left context each hop; the only recurrent state is the
decoder LSTM (h, c), explicit in `decoder`.
pal6 = palettize_weights after conversion, k-means 6 bit, per_grouped_channel g16, threshold 1024, only on constants that
feed a conv, with the same clustering as the shipped (formerly Core AI) asset: the weights its k-means could not
cluster stay fp16 (`kept_fp16_like_shipped`: kmeans1d rounding overflows for |w| > 6.5504; FF/pointwise matrices,
../RESULTS_split.md); without that rule the asset is 16 % smaller (470 MB) with the same WER (coreml_probe/RESULTS.md).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402  (sets HF_HOME to the parakeet cache)
import coremltools as ct  # noqa: E402
import coremltools.optimize.coreml as cto  # noqa: E402
import fastconformer  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from coremltools.converters.mil import Builder as mb  # noqa: E402
from coremltools.converters.mil.frontend.torch.ops import _get_inputs  # noqa: E402
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op  # noqa: E402
from coremltools.optimize.coreml import _quantization_passes as _qp  # noqa: E402
from model_fns import OFFLINE_BUCKETS, DecoderFn, EncoderFn, JointFn, StaticEncoderFn, stream_buckets, write_aux  # noqa: E402

import kmeans_memo  # noqa: E402

OUT = HERE / "out"
SPEC = common.SPECS["unified"]
ENCODER = "parakeet_unified_en_ane_pal6"
STEP = "parakeet_unified_en_step_fp16"
FNS = ["encoder_5s", "encoder_15s", "encoder_30s", "encoder_stream_560ms"]
KMEANS1D_FP16_LIMIT = 65504 / 1e4  # the shipped asset's kmeans1d overflows from here on (that weight stayed fp16)

fastconformer.SUB_LAYOUT = "ft"
_check = torch._check  # Encoder.forward's torch._check(t >= 2) is for torch.export; under jit.trace t is a tensor
torch._check = lambda cond, *a, **k: None if isinstance(cond, torch.Tensor) else _check(cond, *a, **k)
_rel_shift = fastconformer.rel_shift
fastconformer.rel_shift = lambda bd, t: _rel_shift(bd, int(t))  # static T under jit.trace -> blocked shift


@register_torch_op(torch_alias=["int"], override=True)  # numpy 2.x: int() of a shape-(1,) array (gigaam exporter)
def _int(context, node):
    (x,) = _get_inputs(context, node, expected=1)
    if x.can_be_folded_to_const():
        res = mb.const(val=np.int32(np.asarray(x.val).reshape(-1)[0]), name=node.name)
    else:
        res = mb.cast(x=mb.squeeze(x=x) if len(x.shape) else x, dtype="int32", name=node.name)
    context.add(res, node.name)


def frames(fn: str) -> int:
    return OFFLINE_BUCKETS[fn] if fn in OFFLINE_BUCKETS else stream_buckets()[fn][0]


def pal6(m, stats: dict):
    orig = _qp.palettize_weights.blockwise_compress

    def compress(data, mode, nbits, block_sizes, *a, **kw):
        if kept_fp16_like_shipped(data):
            stats["fp16_like_shipped"] = stats.get("fp16_like_shipped", 0) + 1
            return None
        res = orig(data, mode, nbits, block_sizes, *a, **kw)
        stats["lut"] = stats.get("lut", 0) + (res is not None)
        return res

    g = cto.OpPalettizerConfig(mode="kmeans", nbits=6, granularity="per_grouped_channel", group_size=16,
                               weight_threshold=1024)
    skip = {op.name: None for f in m._mil_program.functions.values() for op in f.operations
            if op.op_type == "const" and not all(c.op_type == "conv" for c in op.outputs[0].child_ops)}
    _qp.palettize_weights.blockwise_compress = staticmethod(compress)
    try:
        out = cto.palettize_weights(m, cto.OptimizationConfig(global_config=g, op_name_configs=skip))
    finally:
        _qp.palettize_weights.blockwise_compress = staticmethod(orig)
        kmeans_memo.save()
    return out


def kept_fp16_like_shipped(data) -> bool:
    """True for a weight the shipped asset keeps in fp16. Its palettizer (coreai_opt, the Core AI toolchain until 0.2.5)
    clusters a 16-channel group with kmeans1d when it has >= 10 000 fp16 values, and its rounding (w * 1e4 in fp16)
    overflows for |w| > 6.5504, which gave a non-finite LUT that the export rejected. Smaller groups went through
    sklearn without that rounding. Kept so a re-export reproduces the shipped weights."""
    w = np.asarray(data, np.float32)
    return w.size // max(1, w.shape[0]) * 16 >= 10_000 and float(np.abs(w).max()) >= KMEANS1D_FP16_LIMIT


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def compile_package(pkg: Path) -> Path:
    mlc = OUT / f"{pkg.stem}.mlmodelc"
    subprocess.run(["rm", "-rf", str(mlc)], check=True)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(OUT), "--platform", "macOS",
                    "--deployment-target", "26.0"], check=True, capture_output=True)
    return mlc


def save_multifunction(parts: dict[str, Path], default: str, stem: str) -> Path:
    desc = ct.utils.MultiFunctionDescriptor()
    for name, path in parts.items():
        desc.add_function(str(path), src_function_name="main", target_function_name=name)
    desc.default_function_name = default
    pkg = OUT / f"{stem}.mlpackage"
    subprocess.run(["rm", "-rf", str(pkg)], check=True)
    ct.utils.save_multifunction(desc, str(pkg))  # identical const weights are stored once
    return pkg


def save_part(m, name: str) -> Path:
    part = OUT / "parts" / f"{name}.mlpackage"
    subprocess.run(["rm", "-rf", str(part)], check=True)
    part.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(part))
    return part


def convert(mod, example, inputs, outputs):
    with torch.no_grad():
        traced = torch.jit.trace(mod.eval(), example, check_trace=False)
    return ct.convert(traced, inputs=inputs, outputs=[ct.TensorType(n, dtype=np.float16) for n in outputs],
                      convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT16)


def export_encoder(model, sizes: dict) -> None:
    fastconformer.linears_to_convs(model.encoder)
    model.encoder_projector = fastconformer.LinearConv(model.encoder_projector)
    base = EncoderFn(model)
    sb = stream_buckets()
    parts = {}
    stats: dict = {}
    for fn in FNS:
        t = frames(fn)
        mod = StaticEncoderFn(base, sb[fn][1], t, const_mask=True) if fn in sb else StaticEncoderFn(base)
        t0 = time.time()
        m = convert(mod, (torch.randn(1, 128, t), torch.tensor([t - 37], dtype=torch.float32)),
                    [ct.TensorType("features", shape=(1, 128, t), dtype=np.float16),
                     ct.TensorType("length", shape=(1,), dtype=np.float16)], ["encoded"])
        parts[fn] = save_part(pal6(m, stats), fn)
        print(f"[{fn}] converted + pal6 in {time.time() - t0:.0f} s; {stats}", flush=True)
    pkg = save_multifunction(parts, FNS[0], ENCODER)
    mlc = compile_package(pkg)
    sizes[ENCODER] = {"mlpackage": du(pkg), "mlmodelc": du(mlc), "pal6": stats}
    print(f"{ENCODER}: mlpackage {du(pkg) / 1e6:.1f} MB, mlmodelc {du(mlc) / 1e6:.1f} MB", flush=True)


def export_step(model, sizes: dict) -> None:
    h = torch.zeros(2, 1, 640)
    dec = convert(DecoderFn(model), (torch.tensor([[1024]], dtype=torch.int32), h, h.clone()),
                  [ct.TensorType("token", shape=(1, 1), dtype=np.int32),
                   ct.TensorType("h", shape=(2, 1, 640), dtype=np.float16),
                   ct.TensorType("c", shape=(2, 1, 640), dtype=np.float16)], ["decoder_out", "h_out", "c_out"])
    joint = convert(JointFn(model), (torch.randn(1, 640), torch.randn(1, 640)),
                    [ct.TensorType("encoder_frame", shape=(1, 640), dtype=np.float16),
                     ct.TensorType("decoder_out", shape=(1, 640), dtype=np.float16)], ["token_logits"])
    pkg = save_multifunction({"decoder": save_part(dec, "step_decoder"), "joint": save_part(joint, "step_joint")},
                             "decoder", STEP)
    mlc = compile_package(pkg)
    sizes[STEP] = {"mlpackage": du(pkg), "mlmodelc": du(mlc)}
    print(f"{STEP}: mlpackage {du(pkg) / 1e6:.2f} MB, mlmodelc {du(mlc) / 1e6:.2f} MB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["aux", "encoder", "step"])
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    kmeans_memo.install(OUT / "kmeans_memo.pkl")
    sizes_path = OUT / "sizes.json"
    sizes = json.loads(sizes_path.read_text()) if sizes_path.exists() else {}
    if args.only in (None, "aux"):
        write_aux(SPEC, OUT)
        print("aux: mel_filters.f32, window.f32, vocab.json, frontend.json", flush=True)
    if args.only in (None, "step"):
        export_step(common.load_model(SPEC), sizes)
    if args.only in (None, "encoder"):
        export_encoder(common.load_model(SPEC), sizes)
    sizes_path.write_text(json.dumps(sizes, indent=1) + "\n")


if __name__ == "__main__":
    main()
