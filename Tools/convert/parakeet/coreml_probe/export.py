"""Probe: Parakeet Unified EN v3 (then the shipped Core AI `parakeet_unified_en_ane_pal6` + `_step_fp16`) -> Core ML.

    uv run export.py enc --fns encoder_stream_560ms --layers 1 --variants fp16   # small graphs first (ANE compile check)
    uv run export.py enc --variants pal6 --multi    # 4 functions, one pal6 weight set -> out/ane_pal6_24l_multi.mlpackage
    uv run export.py step                           # decoder + joint, fp16 (CPU)  -> out/step_fp16.mlpackage

Graph = the v3 Core AI asset's (exporter removed in 0.2.5, ../RESULTS_split.md; all the ANE fixes):
encoder linears and the joint's encoder projection as 1x1 convs (fastconformer.LinearConv), time-last subsampling
(SUB_LAYOUT "ft"), Transformer-XL relative shift in row blocks (<= 16 384 elements per block), the streaming window's
chunk mask as a constant, `length` as fp16. IO = that asset's functions:
    encoder_<5|15|30>s:     features fp16 [1, 128, 500|1500|3000], length fp16 [1] -> encoded fp16 [1, 640, T']
    encoder_stream_560ms:   features fp16 [1, 128, 616] (the [left 70 | chunk 2 | right 5] window), length fp16 [1]
                            -> encoded fp16 [1, 640, 77]
The streaming window has no encoder cache state: like the v3 asset (model.json "states": none) it recomputes its
5.6 s left context every hop; the only recurrent state is the decoder LSTM (h, c), explicit in `decoder`.
torch.jit.trace sees `x.shape[1]` as a traced value: rel_shift gets int(t), otherwise it takes the flat [T*(2T-1)]
path that fails the ANE compiler from the 15 s bucket on (Bench/README.md).
pal6 = coremltools palettize_weights after conversion, k-means 6 bit, per_grouped_channel g16, threshold 1024, only on
constants feeding a conv (= the weights the shipped asset's palettizer clustered; skips the positional table and the
constant chunk mask).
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
from model_fns import OFFLINE_BUCKETS, DecoderFn, EncoderFn, JointFn, StaticEncoderFn, stream_buckets  # noqa: E402

OUT = HERE / "out"
SPEC = common.SPECS["unified"]
FNS = ["encoder_5s", "encoder_15s", "encoder_30s", "encoder_stream_560ms"]

fastconformer.SUB_LAYOUT = "ft"
_check = torch._check  # Encoder.forward's torch._check(t >= 2) is for torch.export; under jit.trace t is a tensor
torch._check = lambda cond, *a, **k: None if isinstance(cond, torch.Tensor) else _check(cond, *a, **k)
_rel_shift = fastconformer.rel_shift
fastconformer.rel_shift = lambda bd, t: _rel_shift(bd, int(t))  # static T under jit.trace -> blocked shift


@register_torch_op(torch_alias=["int"], override=True)  # numpy 2.x: int() of a shape-(1,) array (gigaam probe)
def _int(context, node):
    (x,) = _get_inputs(context, node, expected=1)
    if x.can_be_folded_to_const():
        res = mb.const(val=np.int32(np.asarray(x.val).reshape(-1)[0]), name=node.name)
    else:
        res = mb.cast(x=mb.squeeze(x=x) if len(x.shape) else x, dtype="int32", name=node.name)
    context.add(res, node.name)


def frames(fn: str) -> int:
    return OFFLINE_BUCKETS[fn] if fn in OFFLINE_BUCKETS else stream_buckets()[fn][0]


import kmeans_memo  # noqa: E402  (k-means memoized per weight content, persisted in out/kmeans_memo.pkl)


def pal6(m):
    g = cto.OpPalettizerConfig(mode="kmeans", nbits=6, granularity="per_grouped_channel", group_size=16,
                               weight_threshold=1024)
    skip = {op.name: None for f in m._mil_program.functions.values() for op in f.operations
            if op.op_type == "const" and not all(c.op_type == "conv" for c in op.outputs[0].child_ops)}
    out = cto.palettize_weights(m, cto.OptimizationConfig(global_config=g, op_name_configs=skip))
    kmeans_memo.save()
    return out


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def save(m, stem: str) -> Path:
    pkg = OUT / f"{stem}.mlpackage"
    subprocess.run(["rm", "-rf", str(pkg), str(OUT / f"{stem}.mlmodelc")], check=True)
    m.save(str(pkg))
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(OUT)], check=True, capture_output=True)
    ops: dict[str, int] = {}
    for fn in m._mil_program.functions.values():
        for op in fn.operations:
            ops[op.op_type] = ops.get(op.op_type, 0) + 1
    sizes = OUT / "sizes.json"
    d = json.loads(sizes.read_text()) if sizes.exists() else {}
    d[stem] = {"mlpackage": du(pkg), "mlmodelc": du(OUT / f"{stem}.mlmodelc"), "ops": ops}
    sizes.write_text(json.dumps(d, indent=1) + "\n")
    print(f"  {stem}: mlpackage {du(pkg) / 1e6:.1f} MB; {sum(ops.values())} ops", flush=True)
    return pkg


def multi(stems: dict[str, str], stem: str, default: str) -> None:
    desc = ct.utils.MultiFunctionDescriptor()
    for fn, s in stems.items():
        desc.add_function(str(OUT / f"{s}.mlpackage"), src_function_name="main", target_function_name=fn)
    desc.default_function_name = default
    pkg = OUT / f"{stem}.mlpackage"
    subprocess.run(["rm", "-rf", str(pkg), str(OUT / f"{stem}.mlmodelc")], check=True)
    ct.utils.save_multifunction(desc, str(pkg))
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(OUT)], check=True, capture_output=True)
    sizes = OUT / "sizes.json"
    d = json.loads(sizes.read_text()) if sizes.exists() else {}
    d[stem] = {"mlpackage": du(pkg), "mlmodelc": du(OUT / f"{stem}.mlmodelc")}
    sizes.write_text(json.dumps(d, indent=1) + "\n")
    print(f"  {stem}: mlpackage {du(pkg) / 1e6:.1f} MB", flush=True)


def convert(mod, example, inputs, outputs):
    with torch.no_grad():
        traced = torch.jit.trace(mod.eval(), example, check_trace=False)
    return ct.convert(traced, inputs=inputs, outputs=[ct.TensorType(n, dtype=np.float16) for n in outputs],
                      convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT16)


def enc(args) -> None:
    kmeans_memo.install(OUT / "kmeans_memo.pkl")
    model = common.load_model(SPEC)
    if args.layers:
        model.encoder.layers = model.encoder.layers[: args.layers]
    fastconformer.linears_to_convs(model.encoder)
    model.encoder_projector = fastconformer.LinearConv(model.encoder_projector)
    base = EncoderFn(model)
    tag = f"{args.layers or 24}l"
    stems: dict[str, dict[str, str]] = {v: {} for v in args.variants}
    for fn in args.fns:
        t = frames(fn)
        sb = stream_buckets()
        mod = (StaticEncoderFn(base, sb[fn][1], t, const_mask=True) if fn in sb else StaticEncoderFn(base))
        t0 = time.time()
        m = convert(mod, (torch.randn(1, 128, t), torch.tensor([t - 37], dtype=torch.float32)),
                    [ct.TensorType("features", shape=(1, 128, t), dtype=np.float16),
                     ct.TensorType("length", shape=(1,), dtype=np.float16)], ["encoded"])
        print(f"[{fn}] converted in {time.time() - t0:.0f}s", flush=True)
        for v in args.variants:
            t0 = time.time()
            mv = m if v == "fp16" else pal6(m)
            if v != "fp16":
                print(f"[{fn}] {v} in {time.time() - t0:.0f}s", flush=True)
            stems[v][fn] = f"{fn}_{v}_{tag}"
            save(mv, stems[v][fn])
    if args.multi:
        for v in args.variants:
            multi(stems[v], f"ane_{v}_{tag}_multi", args.fns[0])


def step(_args) -> None:
    model = common.load_model(SPEC)
    h = torch.zeros(2, 1, 640)
    dec = convert(DecoderFn(model), (torch.tensor([[1024]], dtype=torch.int32), h, h.clone()),
                  [ct.TensorType("token", shape=(1, 1), dtype=np.int32),
                   ct.TensorType("h", shape=(2, 1, 640), dtype=np.float16),
                   ct.TensorType("c", shape=(2, 1, 640), dtype=np.float16)], ["decoder_out", "h_out", "c_out"])
    joint = convert(JointFn(model), (torch.randn(1, 640), torch.randn(1, 640)),
                    [ct.TensorType("encoder_frame", shape=(1, 640), dtype=np.float16),
                     ct.TensorType("decoder_out", shape=(1, 640), dtype=np.float16)], ["token_logits"])
    save(dec, "step_decoder")
    save(joint, "step_joint")
    multi({"decoder": "step_decoder", "joint": "step_joint"}, "step_fp16", "decoder")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["enc", "step"])
    ap.add_argument("--fns", nargs="+", default=FNS)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--variants", nargs="+", default=["pal6"])
    ap.add_argument("--multi", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    (enc if args.what == "enc" else step)(args)


if __name__ == "__main__":
    main()
