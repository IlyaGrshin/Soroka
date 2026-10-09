"""GigaAM v3 e2e_rnnt -> Core ML: the shipped models of the `ru` pack (promoted from ../coreml_probe, 2026-10-08).

    uv run export.py                      # aux files + step + encoder (5 buckets, pal6, multifunction) -> out/
    uv run export.py --only aux           # just the files next to the models (seconds; no conversion)
    uv run export.py --only step          # just the decoder/joint step (seconds)
    uv run export.py --check-only --audio <16 kHz wav>   # torch fp32 vs Core ML (CPU) on a real clip, every function

Outputs (out/, gitignored) = the pack's model directories:
  out/ -> models/gigaam_v3_e2e_rnnt/
    gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc    encoder_5s … encoder_30s: features fp16 [1,64,T], length int32 [1]
                                            -> encoded fp16 [1,320,T'] (pal6 weights shared by all functions, ~172 MB)
    gigaam_v3_e2e_rnnt_step_fp16.mlmodelc   decoder: token int32 [1,1], h/c fp16 [1,1,320] -> decoder_out [1,320],
                                            h_out, c_out;  joint: encoder_frame, decoder_out fp16 [1,320]
                                            -> token_logits fp16 [1,1025]  (fp16, CPU, ~3 MB)
    frontend.json, window.f32, mel_filters.f32, vocab.json   (../rnnt_common.write_aux; = the tracked ../out/e2e_rnnt/)
  out/fused/ -> models/gigaam_v3_e2e_rnnt_fused/
    rnnt_step_weights.f16/.json, vocab_scores.json           (../export_rnnt_weights.py; = ../out/e2e_rnnt_fused/)
The `.mlpackage` sources stay next to them. The compiled `.mlmodelc` is what ships: `coremlcompiler` checks it against
macOS 26.0 (`--deployment-target`), so the app never compiles a model on device (only the ANE specialization, which
Core ML caches per app).

Graph = the shipped pal6_v2 graph (first built for the Core AI runtime, removed in 0.2.5; gigaam/RESULTS_palettize.md):
rnnt_common.Encoder (pad-masked static bucket, int32 `length`, time-last masks) with every encoder nn.Linear and the
joint's encoder projection as a 1x1 conv (rnnt_common.LinearConv), and the 20/30 s attention in ATT_MAX_SCORES query
blocks (`_attention_static`: under torch.jit.trace `x.shape[1]` is not a Python int, so without it the blocks are
skipped). fp16 compute, opset macOS 15.
pal6 = palettize_weights(kmeans, 6 bits, per_grouped_channel, group 16, weight_threshold 1024) after conversion: the
same settings and clustering as the shipped (formerly Core AI) asset (kmeans1d for blocks with >= 10k fp16 values,
sklearn KMeans(random_state=0) otherwise). K-means results are memoized per weight content (kmeans_memo.py,
out/kmeans_memo.pkl): the first run takes 11-25 min, later runs ~20 s per bucket. Copy ../coreml_probe/out/kmeans_memo.pkl
here to reuse the probe's clusters (same weights, same settings, same result).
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
import common  # noqa: E402  (sets HF_HOME; GIGAAM_CACHE=<main checkout>/Tools/convert/.cache from a worktree)
import coremltools as ct  # noqa: E402
import coremltools.optimize.coreml as cto  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from export_rnnt_weights import write_step_weights  # noqa: E402
from rnnt_common import (  # noqa: E402
    ATT_MAX_SCORES, BUCKETS, Decoder, Encoder, Joint, LinearConv, linears_to_convs, load_asr, write_aux,
)

from coremltools.converters.mil import Builder as mb  # noqa: E402
from coremltools.converters.mil.frontend.torch.ops import _get_inputs  # noqa: E402
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op  # noqa: E402

import kmeans_memo  # noqa: E402

OUT = HERE / "out"
TARGET = ct.target.macOS15
ENCODER = "gigaam_v3_e2e_rnnt_fp16_ane"
STEP = "gigaam_v3_e2e_rnnt_step_fp16"
SECONDS = (5, 10, 15, 20, 30)
BLANK, D = 1024, 320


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


def _attention_static(self, attn, x, cos, sin, key_bias):
    """rnnt_common.Encoder._attention with the frame count as a Python int (bakes the bucket's T' and its query
    blocks into the trace: 20 s 2 blocks, 30 s 5 blocks, as in the shipped asset)."""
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


def build_encoder(asr) -> Encoder:
    enc = Encoder(asr).eval()
    enc._attention = _attention_static.__get__(enc)
    linears_to_convs(enc.layers)
    enc.proj = LinearConv(enc.proj)
    return enc


def convert_bucket(enc: Encoder, seconds: int) -> ct.models.MLModel:
    t = BUCKETS[f"encoder_{seconds}s"]
    example = (torch.randn(1, common.N_MELS, t), torch.tensor([t - 37], dtype=torch.int32))
    with torch.no_grad():
        traced = torch.jit.trace(StaticEncoder(enc).eval(), example, check_trace=False)
    return ct.convert(traced,
                      inputs=[ct.TensorType("features", shape=(1, common.N_MELS, t), dtype=np.float16),
                              ct.TensorType("length", shape=(1,), dtype=np.int32)],
                      outputs=[ct.TensorType("encoded", dtype=np.float16)],
                      convert_to="mlprogram", minimum_deployment_target=TARGET,
                      compute_precision=ct.precision.FLOAT16)


def pal6(m: ct.models.MLModel) -> ct.models.MLModel:
    g = cto.OpPalettizerConfig(mode="kmeans", nbits=6, granularity="per_grouped_channel", group_size=16,
                               weight_threshold=1024)
    out = cto.palettize_weights(m, cto.OptimizationConfig(global_config=g))
    kmeans_memo.save()
    return out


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


def export_encoder(asr, sizes: dict) -> None:
    enc = build_encoder(asr)
    parts = {}
    for s in SECONDS:
        t0 = time.time()
        m = pal6(convert_bucket(enc, s))
        part = OUT / "parts" / f"encoder_{s}s.mlpackage"
        subprocess.run(["rm", "-rf", str(part)], check=True)
        part.parent.mkdir(parents=True, exist_ok=True)
        m.save(str(part))
        parts[f"encoder_{s}s"] = part
        print(f"[encoder_{s}s] converted + pal6 in {time.time() - t0:.0f} s", flush=True)
    pkg = save_multifunction(parts, "encoder_5s", ENCODER)
    mlc = compile_package(pkg)
    sizes[ENCODER] = {"mlpackage": du(pkg), "mlmodelc": du(mlc)}
    print(f"{ENCODER}: mlpackage {du(pkg) / 1e6:.1f} MB, mlmodelc {du(mlc) / 1e6:.1f} MB", flush=True)


def convert_step(mod, example, inputs, outputs) -> ct.models.MLModel:
    with torch.no_grad():
        traced = torch.jit.trace(mod.eval(), example, check_trace=False)
    return ct.convert(traced, inputs=inputs, outputs=[ct.TensorType(n, dtype=np.float16) for n in outputs],
                      convert_to="mlprogram", minimum_deployment_target=TARGET,
                      compute_precision=ct.precision.FLOAT16)


def export_step(asr, sizes: dict) -> None:
    h = torch.zeros(1, 1, D)
    dec = convert_step(Decoder(asr), (torch.tensor([[BLANK]], dtype=torch.int32), h, h.clone()),
                       [ct.TensorType("token", shape=(1, 1), dtype=np.int32),
                        ct.TensorType("h", shape=(1, 1, D), dtype=np.float16),
                        ct.TensorType("c", shape=(1, 1, D), dtype=np.float16)],
                       ["decoder_out", "h_out", "c_out"])
    joint = convert_step(Joint(asr), (torch.randn(1, D), torch.randn(1, D)),
                         [ct.TensorType("encoder_frame", shape=(1, D), dtype=np.float16),
                          ct.TensorType("decoder_out", shape=(1, D), dtype=np.float16)],
                         ["token_logits"])
    parts = {}
    for name, m in (("decoder", dec), ("joint", joint)):
        part = OUT / "parts" / f"step_{name}.mlpackage"
        subprocess.run(["rm", "-rf", str(part)], check=True)
        part.parent.mkdir(parents=True, exist_ok=True)
        m.save(str(part))
        parts[name] = part
    pkg = save_multifunction(parts, "decoder", STEP)
    mlc = compile_package(pkg)
    sizes[STEP] = {"mlpackage": du(pkg), "mlmodelc": du(mlc)}
    print(f"{STEP}: mlpackage {du(pkg) / 1e6:.2f} MB, mlmodelc {du(mlc) / 1e6:.2f} MB", flush=True)


def check(asr, audio_path: Path | None) -> None:
    """torch fp32 vs Core ML (CPU, no ANE compile) on one real clip per encoder bucket, and the step on random state."""
    import soundfile as sf
    enc = build_encoder(asr)
    if audio_path:
        audio, sr = sf.read(str(audio_path), dtype="float32")
        assert sr == 16000
    else:  # no clip given: a synthetic chirp (checks the graph, not the speech path)
        tt = np.arange(16000 * 4) / 16000
        audio = (0.1 * np.sin(2 * np.pi * (200 + 300 * tt) * tt)).astype(np.float32)
    feats = common.log_mel(audio, *common.frontend_arrays(asr))
    frames = feats.shape[1]
    keep = []  # Core ML releases input bindings lazily: keep inputs alive (coreml_probe/RESULTS.md, pitfalls)
    for s in SECONDS:
        t = BUCKETS[f"encoder_{s}s"]
        n = min(frames, t)
        x = np.zeros((1, common.N_MELS, t), np.float32)
        x[0, :, :n] = feats[:, :n]
        with torch.no_grad():
            ref = enc(torch.from_numpy(x), torch.tensor([n], dtype=torch.int32)).numpy()[0]
        m = ct.models.CompiledMLModel(str(OUT / f"{ENCODER}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_ONLY,
                                      function_name=f"encoder_{s}s")
        feed = {"features": x.astype(np.float16), "length": np.array([n], np.int32)}
        keep.append(feed)
        got = np.asarray(m.predict(feed)["encoded"], np.float32)[0]
        valid = ((n - 1) // 2 + 1 - 1) // 2 + 1
        a, b = ref[:, :valid], got[:, :valid]
        cos = (a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-9)
        print(f"encoder_{s}s: mean |Δ| {np.abs(a - b).mean():.4f}, max {np.abs(a - b).max():.3f}, "
              f"cosine mean {cos.mean():.5f} min {cos.min():.4f} ({valid} frames)", flush=True)
    rng = np.random.default_rng(0)
    dec, jnt = Decoder(asr).eval(), Joint(asr).eval()
    md = ct.models.CompiledMLModel(str(OUT / f"{STEP}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_ONLY,
                                   function_name="decoder")
    mj = ct.models.CompiledMLModel(str(OUT / f"{STEP}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_ONLY,
                                   function_name="joint")
    dmax = jmax = 0.0
    for tok in (BLANK, 5, 300, 1000):
        h = (rng.standard_normal((1, 1, D)) * 0.5).astype(np.float16)
        c = (rng.standard_normal((1, 1, D)) * 2).astype(np.float16)
        with torch.no_grad():
            ref = dec(torch.tensor([[tok]], dtype=torch.int32), torch.from_numpy(h.astype(np.float32)),
                      torch.from_numpy(c.astype(np.float32)))
        feed = {"token": np.array([[tok]], np.int32), "h": h, "c": c}
        keep.append(feed)
        out = md.predict(feed)
        for k, r in zip(("decoder_out", "h_out", "c_out"), ref):
            dmax = max(dmax, float(np.abs(np.asarray(out[k], np.float32) - r.numpy()).max()))
        e = rng.standard_normal((1, D)).astype(np.float16)
        d = np.asarray(out["decoder_out"], np.float16).reshape(1, D)
        with torch.no_grad():
            rj = jnt(torch.from_numpy(e.astype(np.float32)), torch.from_numpy(d.astype(np.float32))).numpy()
        feed = {"encoder_frame": e, "decoder_out": d}
        keep.append(feed)
        gj = np.asarray(mj.predict(feed)["token_logits"], np.float32)
        jmax = max(jmax, float(np.abs(gj - rj).max()))
        assert gj.argmax() == rj.argmax() or abs(rj.max() - rj[0, gj.argmax()]) < 0.05
    print(f"step: decoder max |Δ| {dmax:.4f}, joint max |Δ| {jmax:.4f} (fp16 vs torch fp32)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["aux", "encoder", "step"])
    ap.add_argument("--check", action="store_true", help="compare with torch fp32 on the CPU after exporting")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--audio", type=Path, help="16 kHz clip for --check (e.g. a FLEURS-ru file under Bench/data)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    kmeans_memo.install(OUT / "kmeans_memo.pkl")
    sizes_path = OUT / "sizes.json"
    sizes = json.loads(sizes_path.read_text()) if sizes_path.exists() else {}
    asr, snap = load_asr()
    if not args.check_only:
        if args.only in (None, "aux"):
            write_aux(asr, OUT)
            write_step_weights(asr, snap, OUT / "fused")
            print("aux: frontend.json, window.f32, mel_filters.f32, vocab.json, fused/", flush=True)
        if args.only in (None, "step"):
            export_step(asr, sizes)
        if args.only in (None, "encoder"):
            export_encoder(asr, sizes)
        sizes_path.write_text(json.dumps(sizes, indent=1) + "\n")
    if args.check or args.check_only:
        check(asr, args.audio)


if __name__ == "__main__":
    main()
