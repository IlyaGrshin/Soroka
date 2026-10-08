"""Probe: GigaAM v3 e2e_rnnt encoder (the shipped pal6_v2 graph) -> Core ML .mlpackage (macOS 15 opset).

    uv run export.py --buckets 5 [--layers 2] [--variants fp16 pal6]     # -> out/enc_<variant>_<L>l_<s>s.mlpackage/.mlmodelc
    uv run export.py --buckets 5 10 15 20 30 --variants pal6 --multi      # one multifunction package, weights shared

Graph = ../palettize_rnnt.py `build pal6_v2`: rnnt_common.Encoder (pad-masked static bucket, int32 `length`, rotary
attention in query blocks for 20/30 s, time-last masks) with every encoder nn.Linear and the joint's encoder projection
as a 1x1 conv (probe_buckets.LinearConv). IO = the Core AI asset's encoder_<N>s function:
    features fp16 [1, 64, T_bucket], length int32 [1]  ->  encoded fp16 [1, 320, T'].
pal6 = coremltools palettize_weights, k-means 6-bit, per_grouped_channel, group 16, weight threshold 1024 - the same
settings as coreai_opt's palettize_weights in palettize_rnnt.py, and the same clustering code (kmeans1d for blocks with
>= 10k fp16 values, sklearn KMeans(random_state=0) otherwise), applied after conversion on fp16 weights.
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
import common  # noqa: E402  (sets HF_HOME to Tools/convert/.cache/hf)
import coremltools as ct  # noqa: E402
import coremltools.optimize.coreml as cto  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from probe_buckets import LinearConv, linears_to_convs  # noqa: E402
from rnnt_common import ATT_MAX_SCORES, BUCKETS, Encoder, load_asr  # noqa: E402

from coremltools.converters.mil import Builder as mb  # noqa: E402
from coremltools.converters.mil.frontend.torch.ops import _get_inputs  # noqa: E402
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op  # noqa: E402

OUT = HERE / "out"


# coremltools 9.0 folds aten::Int on a constant with int(x.val); with numpy 2.x a shape-(1,) array no longer converts
# to a Python scalar (TypeError). Same converter, but through .item().
@register_torch_op(torch_alias=["int"], override=True)
def _int(context, node):
    (x,) = _get_inputs(context, node, expected=1)
    if x.can_be_folded_to_const():
        res = mb.const(val=np.int32(np.asarray(x.val).reshape(-1)[0]), name=node.name)
    else:
        res = mb.cast(x=mb.squeeze(x=x) if len(x.shape) else x, dtype="int32", name=node.name)
    context.add(res, node.name)


TARGET = ct.target.macOS15


def _attention_static(self, attn, x, cos, sin, key_bias):
    """rnnt_common.Encoder._attention with the frame count as a Python int. Under torch.jit.trace `x.shape[1]` is a
    traced value, so the original takes the unblocked branch; int() bakes the bucket's static T' into the graph and
    restores the ATT_MAX_SCORES query blocks of the Core AI pal6_v2 asset (20 s: 2 blocks, 30 s: 5 blocks)."""
    t = int(x.shape[1])
    h, dk = attn.h, attn.d_k
    xr = x[0].view(t, h, dk)
    c, s = cos[:, 0], sin[:, 0]
    qk_in = (xr * c + self._rotate_half(xr) * s).reshape(1, t, h * dk)
    q = attn.linear_q(qk_in).view(1, t, h, dk).transpose(1, 2)
    k = attn.linear_k(qk_in).view(1, t, h, dk).transpose(1, 2)
    v = attn.linear_v(x).view(1, t, h, dk).transpose(1, 2)
    kt = k.transpose(-2, -1)
    r = t if h * t * t <= ATT_MAX_SCORES else max(1, ATT_MAX_SCORES // (h * t))
    outs = []
    for i0 in range(0, t, r):
        scores = torch.matmul(q[:, :, i0: i0 + r] if r != t else q, kt) * (1.0 / dk ** 0.5)
        if key_bias is not None:
            scores = scores + key_bias
        outs.append(torch.matmul(torch.softmax(scores, dim=-1), v))
    out = (outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)).transpose(1, 2).reshape(1, t, h * dk)
    return attn.linear_out(out)


class StaticEncoder(torch.nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, features, length):
        return self.enc(features, length)


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def encoder(layers: int | None, blocks: bool = True) -> Encoder:
    asr, _ = load_asr()
    enc = Encoder(asr).eval()
    if blocks:
        enc._attention = _attention_static.__get__(enc)
    if layers is not None:
        enc.layers = enc.layers[:layers]
    linears_to_convs(enc.layers)
    enc.proj = LinearConv(enc.proj)
    return enc


def convert(enc: Encoder, seconds: int) -> ct.models.MLModel:
    t = BUCKETS[f"encoder_{seconds}s"]
    example = (torch.randn(1, common.N_MELS, t), torch.tensor([t - 37], dtype=torch.int32))
    with torch.no_grad():
        traced = torch.jit.trace(StaticEncoder(enc).eval(), example, check_trace=False)
    return ct.convert(
        traced,
        inputs=[ct.TensorType("features", shape=(1, common.N_MELS, t), dtype=np.float16),
                ct.TensorType("length", shape=(1,), dtype=np.int32)],
        outputs=[ct.TensorType("encoded", dtype=np.float16)],
        convert_to="mlprogram",
        minimum_deployment_target=TARGET,
        compute_precision=ct.precision.FLOAT16,
    )


# The buckets share every weight: k-means memoized per weight content and persisted (kmeans_memo.py), so each bucket
# after the first (and every later run) reuses the clusters (~11 min per 16-layer bucket otherwise). Same result.
import kmeans_memo  # noqa: E402

kmeans_memo.install(OUT / "kmeans_memo.pkl")


def pal6(m: ct.models.MLModel) -> ct.models.MLModel:
    g = cto.OpPalettizerConfig(mode="kmeans", nbits=6, granularity="per_grouped_channel", group_size=16,
                               weight_threshold=1024)
    out = cto.palettize_weights(m, cto.OptimizationConfig(global_config=g))
    kmeans_memo.save()
    return out


def save(m: ct.models.MLModel, stem: str, sizes: dict) -> Path:
    pkg = OUT / f"{stem}.mlpackage"
    subprocess.run(["rm", "-rf", str(pkg), str(OUT / f"{stem}.mlmodelc")], check=True)
    m.save(str(pkg))
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(OUT)], check=True, capture_output=True)
    mlc = OUT / f"{stem}.mlmodelc"
    ops: dict[str, int] = {}
    for fn in m._mil_program.functions.values():
        for op in fn.operations:
            ops[op.op_type] = ops.get(op.op_type, 0) + 1
    sizes[stem] = {"mlpackage": du(pkg), "mlmodelc": du(mlc), "ops": ops}
    print(f"  {stem}: mlpackage {du(pkg) / 1e6:.1f} MB, mlmodelc {du(mlc) / 1e6:.1f} MB", flush=True)
    return pkg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", nargs="+", type=int, default=[5])
    ap.add_argument("--layers", type=int)
    ap.add_argument("--variants", nargs="+", default=["fp16", "pal6"])
    ap.add_argument("--multi", action="store_true", help="also save one multifunction package of all buckets")
    ap.add_argument("--no-blocks", action="store_true",
                    help="full [1,16,T,T] attention on 20/30 s (the first probe; traced shapes skip the query blocks)")
    ap.add_argument("--tag", default="", help="stem suffix, e.g. 'b' -> enc_pal6b_16l_20s")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    sizes_path = OUT / "sizes.json"
    sizes = json.loads(sizes_path.read_text()) if sizes_path.exists() else {}
    enc = encoder(args.layers, blocks=not args.no_blocks)
    tag = f"{args.layers or 16}l"
    for s in args.buckets:
        t0 = time.time()
        fp16 = convert(enc, s)
        print(f"[{s}s] converted in {time.time() - t0:.0f}s", flush=True)
        for v in args.variants:
            t0 = time.time()
            m = fp16 if v == "fp16" else pal6(fp16)
            if v != "fp16":
                print(f"[{s}s] {v} in {time.time() - t0:.0f}s", flush=True)
            save(m, f"enc_{v}{args.tag}_{tag}_{s}s", sizes)
    if args.multi:  # one package, one function per bucket; identical const weights are deduplicated by coremltools
        for v in args.variants:
            desc = ct.utils.MultiFunctionDescriptor()
            for s in args.buckets:
                desc.add_function(str(OUT / f"enc_{v}{args.tag}_{tag}_{s}s.mlpackage"), src_function_name="main",
                                  target_function_name=f"encoder_{s}s")
            desc.default_function_name = f"encoder_{args.buckets[0]}s"
            stem = f"enc_{v}{args.tag}_{tag}_multi"
            pkg = OUT / f"{stem}.mlpackage"
            subprocess.run(["rm", "-rf", str(pkg), str(OUT / f"{stem}.mlmodelc")], check=True)
            t0 = time.time()
            ct.utils.save_multifunction(desc, str(pkg))
            subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(OUT)], check=True,
                           capture_output=True)
            sizes[stem] = {"mlpackage": du(pkg), "mlmodelc": du(OUT / f"{stem}.mlmodelc")}
            print(f"  {stem}: mlpackage {du(pkg) / 1e6:.1f} MB, mlmodelc {du(OUT / f'{stem}.mlmodelc') / 1e6:.1f} MB "
                  f"({time.time() - t0:.0f}s)", flush=True)
    sizes_path.write_text(json.dumps(sizes, indent=1) + "\n")


if __name__ == "__main__":
    main()
