"""Bisect the e2e_rnnt static buckets on the Neural Engine with truncated encoders (RESULTS_palettize.md, «ANE re-check»).

    ../.venv/bin/python gigaam/probe_buckets.py build <out_dir> --layers N --buckets encoder_10s[,…] [--variant pal6|fp16]
                        [--conv-linears] [--length-f16]
    ../.venv/bin/python gigaam/probe_buckets.py feats <audio> <seconds> <bucket_frames> <out.f16>   # prints valid frames

build: one asset <out_dir>/probe.aimodel with the given static bucket functions of an N-layer encoder (same masks,
same post-conversion palettization as palettize_rnnt.py). Compile it with `coreai-build compile`, then compare ANE
and CPU outputs with `soroka-bench runner-load --features … --length … --dump …` and parakeet/ane_compare.py diff.
--conv-linears: every nn.Linear of the encoder (+ the joint's encoder projection) as a 1x1 conv (Parakeet finding: a
LUT weight behind nn.Linear's transpose is miscomputed on the ANE). --length-f16: fp16 `length` input.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import common
from rnnt_common import BUCKETS, Encoder, load_asr


class LinearConv(nn.Module):
    """nn.Linear as a 1x1 conv over [..., T, in] (same math; see parakeet/fastconformer.LinearConv)."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.conv = nn.Conv1d(lin.in_features, lin.out_features, 1, bias=lin.bias is not None)
        self.conv.weight.data = lin.weight.detach()[:, :, None].clone()
        if lin.bias is not None:
            self.conv.bias.data = lin.bias.detach().clone()

    def forward(self, x):
        shape = x.shape
        y = self.conv(x.reshape(1, -1, shape[-1]).transpose(1, 2)).transpose(1, 2)
        return y.reshape(*shape[:-1], y.shape[-1])


def linears_to_convs(module: nn.Module) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LinearConv(child))
        else:
            linears_to_convs(child)
    return module


SKIP: set[str] = set()  # probes: "att" (attention -> linear_out(x)), "conv" (conv module -> 0), "ff", "sub" masks


def encoder(layers: int | None = None, conv_linears: bool = False) -> Encoder:
    asr, _ = load_asr()
    enc = Encoder(asr).eval()
    if "att" in SKIP:
        enc._attention = lambda attn, x, cos, sin, key_bias: attn.linear_out(x)
    if "attsm" in SKIP:  # attention without the softmax/matmuls over keys (rotary + projections only)
        enc._attention = lambda attn, x, cos, sin, key_bias: attn.linear_out(
            attn.linear_q((x[0].view(x.shape[1], attn.h, attn.d_k) * cos[:, 0]).reshape(1, x.shape[1], -1)))
    if "conv" in SKIP:
        enc._conv = lambda conv, x, valid: x * 0.0
    if layers is not None:
        enc.layers = enc.layers[:layers]
    if conv_linears:
        linears_to_convs(enc.layers)
        enc.proj = LinearConv(enc.proj)
    return enc


def build(out: Path, layers: int, buckets: list[str], variant: str, conv_linears: bool, length_f16: bool) -> None:
    from coreai_torch import TorchConverter
    import export_rnnt
    from export_rnnt import StaticEncoder, export_program, io_names, metadata
    from palettize_rnnt import palettize_program, sensitive_fingerprints
    enc = encoder(layers, conv_linears)
    sensitive = sensitive_fingerprints(enc)
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    for fn in buckets:
        t = BUCKETS[fn]
        ex = (torch.randn(1, common.N_MELS, t), torch.tensor([t - 37], dtype=torch.float32 if length_f16 else torch.int32))
        ep = export_program(StaticEncoder(enc), ex, None)
        ins, outs = io_names(fn)
        conv.add_exported_program(ep, input_names=ins, output_names=outs, entrypoint_name=fn)
    program = conv.to_coreai()
    if variant != "fp16":
        program = palettize_program(program, variant, sensitive)
    out.mkdir(parents=True, exist_ok=True)
    program.save_asset(out / "probe.aimodel", metadata("fp16_ane"))
    print(f"saved {out / 'probe.aimodel'} layers={layers} buckets={buckets} variant={variant} "
          f"conv_linears={conv_linears} length_f16={length_f16}", flush=True)


def feats(audio: str, seconds: float, bucket: int, out: str) -> None:
    import soundfile as sf
    x, sr = sf.read(audio, dtype="float32")
    assert sr == 16000, sr
    if seconds > len(x) / sr:  # loop the clip up to the requested length (long buckets)
        x = np.tile(x, int(np.ceil(seconds * sr / len(x))))
    x = x[: int(seconds * sr)]
    m = common.log_mel(x, *common.load_frontend_arrays())
    n = min(m.shape[1], bucket)
    buf = np.zeros((1, common.N_MELS, bucket), np.float16)
    buf[0, :, :n] = m[:, :n]
    buf.tofile(out)
    print(n)


if __name__ == "__main__":
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
    SKIP.update(filter(None, arg("--skip", "").split(",")))
    if sys.argv[1] == "build":
        t0 = time.time()
        build(Path(sys.argv[2]), int(arg("--layers", "16")), arg("--buckets", "encoder_10s").split(","),
              arg("--variant", "pal6"), "--conv-linears" in sys.argv, "--length-f16" in sys.argv)
        print(f"in {time.time() - t0:.0f}s")
    else:
        feats(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
