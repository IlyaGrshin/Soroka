"""Palettized (k-means LUT) variants of the GigaAM-v3 e2e_rnnt ANE encoder asset.

    uv run gigaam/palettize_rnnt.py build <variant>         # -> out/e2e_rnnt_<variant>/ (encoder + symlinks)
    uv run gigaam/palettize_rnnt.py ref                     # torch fp32 reference clips -> out/e2e_rnnt_pal_ref/
    uv run gigaam/palettize_rnnt.py probe <dir> [buckets]   # one ANE load, latency + diff vs fp32 (own process!)

Variants (weights only; activations stay fp16; static buckets encoder_5s…30s, same I/O as fp16_ane).
Post-conversion passes on the Core AI program (coreai_opt.coreai_utils.palettize_weights) — these compile
for the M4 Neural Engine without "unsupported dequantize_lut":
  pal6     6-bit LUT, per-grouped-channel, group 16
  pal8     8-bit LUT, per-tensor
  pal4     4-bit LUT, per-tensor
  pal4g    4-bit LUT, per-grouped-channel, group 16
  pal4mix  pal4g, but subsampling convs, blocks 0 and 15 and the joint's encoder projection at 6-bit g16
  <v>_v2   (e.g. pal6_v2, shipped) the same LUT with every encoder nn.Linear as a 1x1 conv: the v1 assets' 10–30 s buckets
           never compiled for the Neural Engine (silent GPU fallback with LUT weights → garbage); see RESULTS_palettize.md
Torch-level KMeansPalettizer (before export) — the LUT ends up behind reshapes; the ANE compiler reports
"Unsupported mps.dequantize_lut op for this ANE architecture" and the first ANE inference aborts the process:
  tpal6    KMeansPalettizerConfig.presets.w6 (group 16)
  tpal8    presets.w8 (per-tensor)
  tpal4mix presets.w4 for blocks 1..14; subsampling, blocks 0/15 and the joint's encoder projection at w6
Each variant directory holds the encoder under the name the app/bench expects
(`gigaam_v3_e2e_rnnt_fp16_ane.aimodel`) plus symlinks to the front-end/vocab/step files of out/e2e_rnnt/,
so `soroka-bench asr --engine gigaam-rnnt --model out/e2e_rnnt_<variant>` works unchanged.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

import numpy as np
import torch

import common
from rnnt_common import BUCKETS, OUT, Encoder, encoder_frames, load_asr

VARIANTS = ("pal6", "pal8", "pal4", "pal4g", "pal4mix", "tpal6", "tpal8", "tpal4mix")
LINKS = ("frontend.json", "window.f32", "mel_filters.f32", "vocab.json", "model.json",
         "gigaam_v3_e2e_rnnt_step_fp16.aimodel")
ENC_NAME = "gigaam_v3_e2e_rnnt_fp16_ane.aimodel"
REF = OUT.parent / "e2e_rnnt_pal_ref"


def palettize(enc: Encoder, variant: str) -> Encoder:
    from coreai_opt import ExportBackend
    from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig
    from export_rnnt import StaticEncoder, examples
    P = KMeansPalettizerConfig.presets
    if variant == "tpal6":
        cfg = P.w6(group_size=16)
    elif variant == "tpal8":
        cfg = P.w8()
    elif variant == "tpal4mix":
        cfg = P.w4(group_size=16)
        w6 = P.w6(group_size=16).global_config
        for pat in (r"enc\.subsampling\..*", r"enc\.layers\.(0|15)\..*", r"enc\.proj"):
            cfg.module_name_configs[pat] = w6
    else:
        raise ValueError(variant)
    t0 = time.time()
    pal = KMeansPalettizer(StaticEncoder(enc), cfg)
    pal.prepare(example_inputs=examples("encoder_5s"))
    out = pal.finalize(backend=ExportBackend.CoreAI).eval()
    print(f"  [{variant}] k-means in {time.time() - t0:.0f}s", flush=True)
    return out.enc


def _fingerprint(a: np.ndarray) -> int:
    """Layout-independent identity of a weight tensor (the converter may transpose/reshape it)."""
    return hash(np.sort(np.asarray(a, np.float16).ravel()).tobytes())


def sensitive_fingerprints(enc: Encoder) -> set[int]:
    """Subsampling convs, Conformer blocks 0 and 15, and the joint's encoder projection."""
    mods = [enc.subsampling, enc.layers[0], enc.layers[-1], enc.proj]
    return {_fingerprint(p.detach().numpy()) for m in mods for p in m.parameters() if p.dim() > 1}


def palettize_program(program, variant: str, sensitive: set[int] | None = None):
    """MLIR-level k-means palettization (after conversion: the LUT feeds conv/matmul directly)."""
    from coreai_opt.coreai_utils import CompressionGranularity as G, palettize_weights
    from coreai_opt.coreai_utils._coreai_imports import _get_constant_value_as_np_array
    from coreai_opt.coreai_utils.passes import weight_palettization as wp
    t0 = time.time()
    g6 = dict(n_bits=6, granularity=G.PER_GROUPED_CHANNEL, group_size=16)
    g4 = dict(n_bits=4, granularity=G.PER_GROUPED_CHANNEL, group_size=16)
    if variant == "pal4mix":  # two passes: sensitive weights at 6-bit, then everything else at 4-bit
        orig = wp._should_compress_op
        hits = []

        def only(want: bool):
            def pred(op, *a):
                if not orig(op, *a):
                    return False
                hit = _fingerprint(_get_constant_value_as_np_array(op)) in sensitive
                if hit and want:
                    hits.append(1)
                return hit == want
            return pred
        try:
            wp._should_compress_op = only(True)
            program = palettize_weights(program, None, **g6)
            print(f"  [{variant}] 6-bit on {len(hits)} sensitive constants (all functions)", flush=True)
            wp._should_compress_op = only(False)
            out = palettize_weights(program, None, **g4)
        finally:
            wp._should_compress_op = orig
    else:
        kw = {"pal6": g6, "pal4g": g4,
              "pal8": dict(n_bits=8, granularity=G.PER_TENSOR),
              "pal4": dict(n_bits=4, granularity=G.PER_TENSOR)}[variant]
        out = palettize_weights(program, None, **kw)
    print(f"  [{variant}] palettize_weights in {time.time() - t0:.0f}s", flush=True)
    return out


def build(variant: str) -> None:
    from coreai_torch import TorchConverter
    from export_rnnt import StaticEncoder, examples, export_program, io_names, metadata
    d = OUT.parent / f"e2e_rnnt_{variant}"  # pal6_v2 -> e2e_rnnt_pal6_v2
    d.mkdir(parents=True, exist_ok=True)
    path = d / ENC_NAME
    if path.exists():  # never overwrite
        path = path.with_name(f"{path.stem}_{time.strftime('%H%M%S')}.aimodel")
    v2 = variant.endswith("_v2")  # ANE fix (2026-10-06): linears as 1x1 convs (+ blocked attention in rnnt_common)
    variant = variant.removesuffix("_v2")
    asr, _ = load_asr()
    enc = Encoder(asr).eval()
    if v2:
        from probe_buckets import LinearConv, linears_to_convs
        linears_to_convs(enc.layers)
        enc.proj = LinearConv(enc.proj)
    sensitive = sensitive_fingerprints(enc)
    if variant.startswith("t"):
        enc = palettize(enc, variant)
    del asr
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    for fn in BUCKETS:
        t0 = time.time()
        ep = export_program(StaticEncoder(enc), examples(fn), None)
        ins, outs = io_names(fn)
        conv.add_exported_program(ep, input_names=ins, output_names=outs, entrypoint_name=fn)
        print(f"  [{variant}] exported {fn} in {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    program = conv.to_coreai()
    print(f"  [{variant}] to_coreai in {time.time() - t0:.0f}s", flush=True)
    if not variant.startswith("t"):
        program = palettize_program(program, variant, sensitive)
    m = metadata("fp16_ane")
    m.model_description = m.model_description.replace(
        "(fp16_ane)", f"({variant} weights, fp16 activations; ANE{'; linears as 1x1 convs, blocked attention' if v2 else ''})")
    program.save_asset(path, m)
    for name in LINKS:
        link = d / name
        if not link.exists():
            os.symlink(os.path.relpath(OUT / name, d), link)
    print(f"[{variant}] saved {path}", flush=True)


def ref() -> None:
    """Real speech: one ~4 s TTS clip (5 s bucket) and TTS clips concatenated to ~14 s (15 s bucket)."""
    import soundfile as sf
    REF.mkdir(parents=True, exist_ok=True)
    tts = common.ROOT.parents[2] / "Bench/data/tts"
    clips = [sf.read(tts / f"ru_{i:02d}.wav", dtype="float32")[0] for i in range(12)]
    a5 = clips[4]
    a15, i = np.zeros(0, np.float32), 0
    while len(a15) + len(clips[i % 12]) < 14.5 * 16000:
        a15 = np.concatenate([a15, clips[i % 12]])
        i += 1
    asr, _ = load_asr()
    enc = Encoder(asr).eval()
    arrs = common.load_frontend_arrays()
    for name, audio in (("encoder_5s", a5), ("encoder_15s", a15)):
        feats = common.log_mel(audio, *arrs)
        assert feats.shape[1] <= BUCKETS[name], (name, feats.shape)
        with torch.no_grad():
            r = enc(torch.from_numpy(feats)[None])[0].numpy()
        np.save(REF / f"{name}_feats.npy", feats)
        np.save(REF / f"{name}_ref.npy", r)
        print(name, feats.shape, r.shape)


def probe(directory: str, buckets: list[str], unit: str = "ane") -> None:
    import asyncio
    from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions
    opts = (SpecializationOptions.cpu_only() if unit == "cpu" else
            SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))
    loop = asyncio.new_event_loop()
    t0 = time.perf_counter()
    model = loop.run_until_complete(AIModel.load(os.path.join(directory, ENC_NAME), specialization_options=opts))
    res = {"dir": directory, "unit": unit, "load_s": round(time.perf_counter() - t0, 1), "load1": os.getloadavg()[0]}
    for name in buckets:
        fn = model.load_function(name)
        d = fn.desc
        desc = {i: (str(d.input_descriptor(i).dtype), list(d.input_descriptor(i).shape)) for i in d.input_names}
        feats, r = np.load(REF / f"{name}_feats.npy"), np.load(REF / f"{name}_ref.npy")
        n, tb = feats.shape[1], BUCKETS[name]
        x = np.zeros((1, 64, tb), np.float16)
        x[0, :, :n] = feats
        inputs = {"features": x, "length": np.array([n], np.int32)}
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
        ts, c0 = [], time.process_time()
        for _ in range(20):
            t = time.perf_counter()
            call()
            ts.append(time.perf_counter() - t)
        cpu = (time.process_time() - c0) / 20
        diff = np.abs(out - r)
        res[name] = {"median_ms": round(statistics.median(ts) * 1000, 2), "min_ms": round(min(ts) * 1000, 2),
                     "cpu_ms_per_call": round(cpu * 1000, 2),
                     "max_diff": round(float(diff.max()), 3), "mean_diff": round(float(diff.mean()), 4)}
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2])
    elif cmd == "ref":
        ref()
    elif cmd == "probe":
        probe(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else ["encoder_5s", "encoder_15s"],
              sys.argv[4] if len(sys.argv) > 4 else "ane")
