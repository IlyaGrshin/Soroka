"""Parakeet torch modules of the exported functions + the files the app loads next to the models.

Used by coreml/export.py (and coreml_probe/). The Core AI exporter that lived in export.py (multi-function `.aimodel`,
int8/int4 variants, model.json) was removed in 0.2.5; RESULTS*.md keep its measurements.

    write_aux(spec, out): frontend.json, mel_filters.f32, window.f32 (the checkpoint's values), vocab.json
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from common import (
    HOP_LENGTH, LOG_GUARD, N_FFT, N_MELS, NORM_EPS, PREEMPH, SAMPLE_RATE, STREAM_CONTEXTS, WIN_LENGTH, Spec,
    build_vocab, frontend_arrays,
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


def write_aux(spec: Spec, out: Path) -> None:
    """frontend.json, mel_filters.f32, window.f32, vocab.json into `out` (= the tracked ../out/<key>/ copies)."""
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
