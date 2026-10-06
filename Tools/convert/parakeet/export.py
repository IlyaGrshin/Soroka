"""Export Parakeet FastConformer-transducers to multi-function Core AI .aimodel assets.

    uv run export.py --model ultra|unified [--variants fp16 int8 int4] [--meta-only]

Writes out/<key>/:
  <key>_{fp16,int8,int4}.aimodel   functions: encoder, decoder, joint (+ encoder_stream for unified)
  frontend.json, mel_filters.f32, window.f32, vocab.json, model.json
"""

from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np
import torch
from torch import nn

from common import (
    HOP_LENGTH, LOG_GUARD, MAX_SYMBOLS, N_FFT, N_MELS, NORM_EPS, OUT, PREEMPH, SAMPLE_RATE, SPECS,
    STREAM_CONTEXTS, VARIANTS, WIN_LENGTH, Spec, build_vocab, frontend_arrays, load_model,
)

MIN_MEL = 9          # >= 2 encoder frames
MAX_MEL = 8 * 1024   # positional table covers 1024 encoder frames (81.9 s)


class EncoderFn(nn.Module):
    """features [1, 128, T] -> encoded [1, 640, T'] (FastConformer + joint encoder projection)."""

    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.proj = model.encoder_projector

    def forward(self, features):
        return self.proj(self.encoder(features)).transpose(1, 2)


class StreamEncoderFn(nn.Module):
    """Same weights + NeMo chunked_limited_with_rc attention mask from att_context=(left, chunk, right)."""

    def __init__(self, enc_fn: EncoderFn):
        super().__init__()
        self.encoder = enc_fn.encoder
        self.proj = enc_fn.proj

    def forward(self, features, att_context):
        return self.proj(self.encoder(features, att_context)).transpose(1, 2)


class StaticEncoderFn(nn.Module):
    """Static-shape bucket (for the Neural Engine): features zero-padded to a fixed T plus the valid
    mel-frame count `length`; optional baked-in streaming context (left, chunk, right)."""

    def __init__(self, enc_fn: EncoderFn, context: tuple[int, int, int] | None = None, frames: int | None = None,
                 const_mask: bool = False):
        super().__init__()
        self.encoder = enc_fn.encoder
        self.proj = enc_fn.proj
        self.context = context
        self.mask: torch.Tensor | None
        self.register_buffer("mask", None, persistent=False)
        if const_mask and context is not None and frames is not None:
            # The chunk mask of a static window is a constant: computed here, so the graph has no floor/divide index
            # math (on the Neural Engine that math gave wrong attention masks for some frames).
            from fastconformer import chunked_rc_mask
            t = frames
            for _ in range(3):
                t = (t - 1) // 2 + 1
            self.mask = chunked_rc_mask(t, torch.tensor(context, dtype=torch.float32), torch.zeros(1))

    def forward(self, features, length):
        if self.mask is not None:
            ctx = self.mask
        else:
            ctx = None if self.context is None else torch.tensor(self.context, dtype=torch.float32)
        return self.proj(self.encoder(features, ctx, length)).transpose(1, 2)


class DecoderFn(nn.Module):
    """token int32 [1,1], h/c [2,1,640] -> decoder_out [1,640] (projected by joint.pred), h_out, c_out."""

    def __init__(self, model):
        super().__init__()
        self.decoder = model.decoder
        self.proj = model.decoder_projector

    def forward(self, token, h, c):
        out, h2, c2 = self.decoder.step(token, h, c)
        return self.proj(out), h2, c2


class JointFn(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.head = model.joint_head
        self.n_vocab = model.cfg.vocab_size + 1
        self.tdt = bool(model.cfg.durations)

    def forward(self, encoder_frame, decoder_out):
        logits = self.head(torch.relu(encoder_frame + decoder_out))
        if self.tdt:
            return logits[:, : self.n_vocab], logits[:, self.n_vocab:]
        return logits


# dtype of the static buckets' `length` input. int32: its cast to fp16 is not an ANE op ("ANE I/O op can only do F16
# MemRef <-> F32 Tensor cast") and runs outside the ANE region. float32 (-> fp16 input) keeps it on the ANE; lengths
# above 2048 frames then round to even (at most one frame of the pad mask off).
LENGTH_DTYPE = torch.int32
OFFLINE_BUCKETS = {"encoder_5s": 500, "encoder_15s": 1500, "encoder_30s": 3000}  # static mel frames


def stream_buckets() -> dict[str, tuple[int, tuple[int, int, int]]]:
    """Static streaming windows: full window of (left+chunk+right) encoder frames = 8x mel frames."""
    return {f"encoder_stream_{k}": (8 * sum(ctx), ctx) for k, ctx in STREAM_CONTEXTS.items()}


def function_names(spec: Spec, static: bool = True) -> list[str]:
    names = ["encoder"] + (list(OFFLINE_BUCKETS) if static else [])
    if spec.streaming:
        names += ["encoder_stream"] + (list(stream_buckets()) if static else [])
    return names + ["decoder", "joint"]


def static_frames(name: str) -> int | None:
    if name in OFFLINE_BUCKETS:
        return OFFLINE_BUCKETS[name]
    return stream_buckets().get(name, (None,))[0]


def examples(spec: Spec, name: str):
    h = torch.zeros(2, 1, spec.cfg.pred_hidden)
    if name == "encoder":
        return (torch.randn(1, N_MELS, 801),)
    if name == "encoder_stream":
        return (torch.randn(1, N_MELS, 8 * 77), torch.tensor([70, 2, 5], dtype=torch.int32))
    if name == "decoder":
        return (torch.tensor([[spec.cfg.blank_id]], dtype=torch.int32), h, h.clone())
    if name == "joint":
        return (torch.randn(1, spec.cfg.joint_hidden), torch.randn(1, spec.cfg.joint_hidden))
    t = static_frames(name)
    return (torch.randn(1, N_MELS, t), torch.tensor([t - 37], dtype=LENGTH_DTYPE))


def io_names(spec: Spec, name: str):
    if name == "encoder":
        return ["features"], ["encoded"]
    if name == "encoder_stream":
        return ["features", "att_context"], ["encoded"]
    if name == "decoder":
        return ["token", "h", "c"], ["decoder_out", "h_out", "c_out"]
    if name == "joint":
        return ["encoder_frame", "decoder_out"], (["token_logits", "duration_logits"] if spec.cfg.durations
                                                 else ["token_logits"])
    return ["features", "length"], ["encoded"]


def quantize(module: nn.Module, variant: str, example: tuple, *, small: bool = False) -> nn.Module:
    """Weight-only PTQ (no calibration). small=True: decoder/joint, kept at int8 in the int4 variant."""
    if variant == "fp16":
        return module
    from coreai_opt import ExportBackend
    from coreai_opt.quantization import ExecutionMode, Quantizer, QuantizerConfig

    presets = QuantizerConfig.presets
    if variant == "int8" or small:
        config = presets.w8(execution_mode=ExecutionMode.EAGER)  # per-output-channel int8
    else:
        config = presets.w4_per_block(block_size=32, execution_mode=ExecutionMode.EAGER)
        int8 = presets.w8().global_config
        for name, mod in module.named_modules():
            # Depthwise convs ([1024,1,9]) have no input-channel axis to block over, and the tiny
            # first subsampling conv (1 input channel) likewise: keep them int8 per-channel.
            if name.endswith("depthwise_conv") or (isinstance(mod, nn.Conv2d) and mod.in_channels // mod.groups < 32):
                config.module_name_configs[name.replace(".", r"\.")] = int8
    q = Quantizer(module, config)
    q.prepare(example_inputs=example)
    return q.finalize(backend=ExportBackend.CoreAI).eval()


def export_program(module, args, dynamic_shapes):
    from coreai_opt.casting import cast_fp32_to_fp16
    from coreai_torch import get_decomp_table

    with torch.no_grad():
        ep = torch.export.export(module.eval(), args, dynamic_shapes=dynamic_shapes,
                                prefer_deferred_runtime_asserts_over_guards=True)
    ep = ep.run_decompositions(get_decomp_table())
    return cast_fp32_to_fp16(ep)


def build_asset(spec: Spec, variant: str, functions: list[str], *, conv_linears: bool = False,
                const_mask: bool = False):
    """conv_linears: encoder (+ its joint projection) linears as 1x1 convs — for LUT-palettized ANE assets (split.py)."""
    from coreai_torch import TorchConverter

    model = load_model(spec)
    if conv_linears:
        from fastconformer import LinearConv, linears_to_convs
        linears_to_convs(model.encoder)
        model.encoder_projector = LinearConv(model.encoder_projector)
    enc = quantize(EncoderFn(model), variant, examples(spec, "encoder"))
    sb = stream_buckets()
    mods = {"encoder": enc,
            "encoder_stream": StreamEncoderFn(enc),
            "decoder": quantize(DecoderFn(model), variant, examples(spec, "decoder"), small=True),
            "joint": quantize(JointFn(model), variant, examples(spec, "joint"), small=True)}
    mods |= {n: StaticEncoderFn(enc) for n in OFFLINE_BUCKETS}
    mods |= {n: StaticEncoderFn(enc, ctx, frames, const_mask) for n, (frames, ctx) in sb.items()}
    del model
    gc.collect()

    t_mel = torch.export.Dim("t_mel", min=MIN_MEL, max=MAX_MEL)
    dyn = {"encoder": {"features": {2: t_mel}}, "encoder_stream": {"features": {2: t_mel}, "att_context": None}}
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    for fn in functions:
        t0 = time.time()
        ep = export_program(mods[fn], examples(spec, fn), dyn.get(fn))
        ins, outs = io_names(spec, fn)
        conv.add_exported_program(ep, input_names=ins, output_names=outs, entrypoint_name=fn)
        print(f"  [{variant}] exported {fn} in {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    program = conv.to_coreai()
    print(f"  [{variant}] to_coreai in {time.time() - t0:.0f}s", flush=True)
    return program


def metadata(spec: Spec, variant: str):
    from coreai.runtime import AIModelAssetMetadata

    m = AIModelAssetMetadata()
    m.author = ("Moondream (post-train of NVIDIA parakeet-tdt-0.6b-v3)" if spec.kind == "hf" else "NVIDIA") + \
        "; converted for Soroka"
    m.license = spec.license
    m.model_description = (
        f"{spec.repo} ({variant}) FastConformer + {'TDT' if spec.cfg.durations else 'RNN-T'} transducer. "
        "Functions: encoder, decoder, joint" + (", encoder_stream" if spec.streaming else "") +
        ". See model.json / frontend.json next to the asset.")
    m.creation_date = int(time.time())
    return m


def write_meta(spec: Spec, functions: list[str]):
    out = OUT / spec.key
    out.mkdir(parents=True, exist_ok=True)
    win, fb = frontend_arrays(spec)
    fb.astype("<f4").tofile(out / "mel_filters.f32")
    win.astype("<f4").tofile(out / "window.f32")
    frontend = {
        "sample_rate": SAMPLE_RATE,
        "n_fft": N_FFT,
        "win_length": WIN_LENGTH,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "window": "hann_symmetric",
        "window_note": "torch.hann_window(400, periodic=False), zero-padded to n_fft centered "
                       "(56 zeros each side). Exact values in window.f32 (float32 LE, [400]).",
        "center": True,
        "pad_mode": "constant",
        "power": 2.0,
        "log_type": "ln",
        "log_clamp_min": None,
        "log_offset": LOG_GUARD,
        "normalize": "per_feature",
        "normalize_eps": NORM_EPS,
        "preemphasis": PREEMPH,
        "dither": 0.0,
        "mel_scale": "slaney (librosa.filters.mel(sr=16000, n_fft=512, n_mels=128, fmin=0, fmax=8000, "
                     "norm='slaney'))",
        "mel_filters_file": "mel_filters.f32 (float32 LE, row-major [128, 257])",
        "input_scale": "float PCM in [-1, 1] (int16 / 32768), mono 16 kHz",
        "not_expressible_in_schema": [
            "preemphasis is applied to the raw signal before centering: y[0]=x[0], y[n]=x[n]-0.97*x[n-1]",
            "center=True pads n_fft/2=256 zeros on both sides of the (pre-emphasized) signal",
            "log is ln(mel + 2^-24) (additive guard, no clamp)",
            "only the first N//160 frames are valid (N = number of samples); the STFT produces "
            "1 + N//160 frames, DROP the trailing one(s) before normalization and before the encoder",
            "per_feature normalization: for each mel bin, mean and UNBIASED std (divide by T-1) over the "
            "T valid frames; x = (x - mean) / (std + 1e-5). T must be >= 2",
            "streaming (unified encoder_stream): the front-end (including normalization statistics) is "
            "recomputed on every [left|chunk|right] audio window independently, exactly like NeMo's "
            "buffered streaming which runs the preprocessor on the buffer",
        ],
        "model_input": "features [1, 128, T] float16, T = N // 160 valid frames, "
                       f"{MIN_MEL} <= T <= {MAX_MEL}",
    }
    (out / "frontend.json").write_text(json.dumps(frontend, indent=2, ensure_ascii=False) + "\n")
    vocab = build_vocab(spec)
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=0) + "\n")

    cfg = spec.cfg
    n_out = cfg.vocab_size + 1
    tdt = bool(cfg.durations)
    fns = {
        "encoder": {
            "inputs": {"features": {"dtype": "float16", "shape": [1, N_MELS, "T"],
                                    "T_range": [MIN_MEL, MAX_MEL]}},
            "outputs": {"encoded": {"dtype": "float16", "shape": [1, cfg.joint_hidden, "T_enc"],
                                    "note": "already projected by the joint's encoder linear; "
                                            "T_enc = ceil-chain of T: 3x (t-1)//2+1 (= ceil(T/8))"}},
            "note": "full-context (offline) FastConformer",
        },
        "decoder": {
            "inputs": {"token": {"dtype": "int32", "shape": [1, 1],
                                 "note": f"previous emitted token; use blank_id={cfg.blank_id} as start-of-sequence"},
                       "h": {"dtype": "float16", "shape": [cfg.pred_layers, 1, cfg.pred_hidden]},
                       "c": {"dtype": "float16", "shape": [cfg.pred_layers, 1, cfg.pred_hidden]}},
            "outputs": {"decoder_out": {"dtype": "float16", "shape": [1, cfg.joint_hidden],
                                        "note": "already projected by the joint's prediction linear"},
                        "h_out": {"dtype": "float16", "shape": [cfg.pred_layers, 1, cfg.pred_hidden]},
                        "c_out": {"dtype": "float16", "shape": [cfg.pred_layers, 1, cfg.pred_hidden]}},
            "note": "one LSTM prediction-network step; LSTM state passed explicitly (zeros at start)",
        },
        "joint": {
            "inputs": {"encoder_frame": {"dtype": "float16", "shape": [1, cfg.joint_hidden],
                                         "note": "encoded[0, :, t]"},
                       "decoder_out": {"dtype": "float16", "shape": [1, cfg.joint_hidden]}},
            "outputs": {"token_logits": {"dtype": "float16", "shape": [1, n_out],
                                         "note": f"vocab + blank (blank_id={cfg.blank_id}); unnormalized"}},
            "note": "relu(encoder_frame + decoder_out) -> linear",
        },
    }
    if tdt:
        fns["joint"]["outputs"]["duration_logits"] = {
            "dtype": "float16", "shape": [1, len(cfg.durations)], "note": f"durations {cfg.durations}"}
    if "encoder_stream" in functions:
        fns["encoder_stream"] = {
            "inputs": {"features": {"dtype": "float16", "shape": [1, N_MELS, "T"], "T_range": [MIN_MEL, MAX_MEL]},
                       "att_context": {"dtype": "int32", "shape": [3],
                                       "note": "(left, chunk, right) in encoder frames; NeMo "
                                               "chunked_limited_with_rc mask: frame i in chunk c=i//chunk "
                                               "attends to frames [max(c*chunk-left,0), c*chunk+chunk-1+right]"}},
            "outputs": {"encoded": {"dtype": "float16", "shape": [1, cfg.joint_hidden, "T_enc"]}},
            "note": "buffered streaming encoder (NVIDIA unified model streaming mode)",
        }
    for name, t_static in OFFLINE_BUCKETS.items():
        fns[name] = {
            "inputs": {"features": {"dtype": "float16", "shape": [1, N_MELS, t_static],
                                    "note": "valid frames first, zero-padded to the bucket size"},
                       "length": {"dtype": "int32", "shape": [1], "note": "number of valid mel frames"}},
            "outputs": {"encoded": {"dtype": "float16", "shape": [1, cfg.joint_hidden, -(-t_static // 8)],
                                    "note": "use the first T_enc(length) frames only"}},
            "note": f"static-shape offline bucket (<= {t_static / 100:.0f} s) for the Neural Engine; "
                    "same math as `encoder` on the unpadded input (pad-masked)",
        }
    if spec.streaming:
        for name, (t_static, ctx) in stream_buckets().items():
            fns[name] = {
                "inputs": {"features": {"dtype": "float16", "shape": [1, N_MELS, t_static],
                                        "note": "the [left|chunk|right] window's features, zero-padded at the "
                                                "end during ramp-up / final hop"},
                           "length": {"dtype": "int32", "shape": [1], "note": "valid mel frames"}},
                "outputs": {"encoded": {"dtype": "float16", "shape": [1, cfg.joint_hidden, t_static // 8]}},
                "note": f"static streaming window, att_context {list(ctx)} baked in "
                        f"(latency {(ctx[1] + ctx[2]) * 0.08:.2f} s)",
            }
    if tdt:
        algo = {
            "name": "tdt_greedy",
            "steps": [
                "h=c=0; (dec, h, c) = decoder(token=blank_id, h, c); t=0; symbols=0",
                "while t < T_enc: logits = joint(encoded[:, :, t], dec); k = argmax(token_logits); "
                "d = durations[argmax(duration_logits)]",
                "if k != blank: emit k; (dec, h, c) = decoder(k, h, c); symbols += 1",
                "if k == blank and d == 0: d = 1;  if symbols >= max_symbols_per_step and d == 0: d = 1",
                "if d > 0: symbols = 0;  t += d",
            ],
        }
    else:
        algo = {
            "name": "rnnt_greedy",
            "steps": [
                "h=c=0; (dec, h, c) = decoder(token=blank_id, h, c); t=0; symbols=0",
                "while t < T_enc: k = argmax(joint(encoded[:, :, t], dec).token_logits)",
                "if k == blank or symbols >= max_symbols_per_step: t += 1; symbols = 0",
                "else: emit k; (dec, h, c) = decoder(k, h, c); symbols += 1",
            ],
        }
    algo["max_symbols_per_step"] = MAX_SYMBOLS
    model_json = {
        "name": spec.key,
        "source": f"https://huggingface.co/{spec.repo}",
        "license": spec.license,
        "assets": {v: f"{spec.stem}_{v}.aimodel" for v in VARIANTS},
        "architecture": {
            "encoder": "FastConformer (rel-pos MHSA, dw_striding x8 subsampling)",
            "d_model": cfg.d_model, "layers": cfg.n_layers, "heads": cfg.n_heads,
            "subsampling_factor": cfg.sub_factor,
            "encoder_frame_seconds": cfg.sub_factor * HOP_LENGTH / SAMPLE_RATE,
            "transducer": "TDT" if tdt else "RNN-T",
            "vocab_size": cfg.vocab_size, "blank_id": cfg.blank_id,
            "durations": cfg.durations or None,
            "pred_layers": cfg.pred_layers, "pred_hidden": cfg.pred_hidden, "joint_hidden": cfg.joint_hidden,
        },
        "functions": fns,
        "states": "none (LSTM state is explicit decoder input/output; streaming encoder recomputes its "
                  "left context, so no encoder cache)",
        "decoding": algo,
    }
    if spec.streaming:
        model_json["streaming"] = {
            "algorithm": "NeMo buffered streaming (speech_to_text_streaming_infer_rnnt.py, "
                         "att_context_size_as_chunk=true)",
            "encoder_frame_samples": cfg.sub_factor * HOP_LENGTH,
            "contexts": {k: {"left": l, "chunk": c, "right": r,
                             "latency_seconds": (c + r) * cfg.sub_factor * HOP_LENGTH / SAMPLE_RATE}
                         for k, (l, c, r) in STREAM_CONTEXTS.items()},
            "loop": [
                "samples per encoder frame F = 1280; chunk/right/left in frames -> samples *F",
                "buffer = []; first hop appends (chunk+right)*F samples, later hops append chunk*F",
                "buffer keeps at most (left+chunk+right)*F samples (drop oldest); "
                "left_frames = (len(buffer) - (chunk+right)*F) / F (grows 0, chunk, 2*chunk ... left)",
                "on the final hop (end of audio) all buffered audio after left becomes chunk, right = 0",
                "features = frontend(buffer) (normalized per window, N//160 frames); "
                "encoded = encoder_stream(features, att_context=[left, chunk, right])",
                "decode frames encoded[:, :, left_frames : left_frames+chunk] (final hop: to the end) "
                "with the greedy loop, carrying (decoder_out, h, c) across hops",
            ],
            "note": "left_frames must be a multiple of chunk for the mask to align with NeMo "
                    "(true for the listed contexts: 70 % chunk == 0)",
        }
    (out / "model.json").write_text(json.dumps(model_json, indent=2, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(SPECS), required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--meta-only", action="store_true")
    ap.add_argument("--no-static", action="store_true", help="skip the static-shape (ANE) buckets")
    args = ap.parse_args()
    spec = SPECS[args.model]
    functions = function_names(spec, static=not args.no_static)
    write_meta(spec, functions)
    if args.meta_only:
        return
    for variant in args.variants:
        t0 = time.time()
        program = build_asset(spec, variant, functions)
        path = OUT / spec.key / f"{spec.stem}_{variant}.aimodel"
        if path.exists():
            import shutil
            shutil.rmtree(path)
        program.save_asset(path, metadata(spec, variant))
        del program
        gc.collect()
        print(f"[{spec.key}/{variant}] saved {path.name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
