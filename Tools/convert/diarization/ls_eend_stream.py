"""Streaming LS-EEND driver: numpy front-end + Core AI step model (or the original PyTorch
model with --torch). Blueprint for the Swift live-diarization loop (see out/ls_eend/model.json).

    uv run ls_eend_stream.py --name tts_4spk [--model ls_eend_dih3_step_fp16] [--unit cpu]
    uv run ls_eend_stream.py --name tts_4spk --torch      # original FS-EEND code path

Writes out/ls_eend/rttm/<name>.<tag>.rttm (+ .probs.npy) and prints '@@RESULT {json}'.
Core AI runs must be launched in a subprocess (evaluate_ls_eend.py does this).
"""

import argparse
import json
import time

import numpy as np

from common import CACHE, OUT, load_wav, write_rttm
from coreai_rt import emit

LDIR = OUT / "ls_eend"
SR, WIN, HOP, NFFT, CONTEXT, SUB, DELAY = 8000, 200, 80, 256, 7, 10, 9


class Frontend:
    """logmel23_cummn + splice(7) + subsample(10), exactly like FS-EEND extract_fbank,
    written as an offline numpy function (the streaming version only needs a 7-frame
    lookahead and a running mean)."""

    def __init__(self):
        self.mel = np.fromfile(LDIR / "frontend_mel_23x129.f32", dtype="<f4").reshape(23, 129).astype(np.float64)
        w = np.fromfile(LDIR / "frontend_window_200.f32", dtype="<f4").astype(np.float64)
        self.window = np.zeros(NFFT)
        off = (NFFT - WIN) // 2
        self.window[off: off + WIN] = w

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        x = np.pad(audio.astype(np.float64), (NFFT // 2, NFFT // 2))
        n = 1 + len(audio) // HOP
        idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
        spec = np.abs(np.fft.rfft(x[idx] * self.window, axis=1))
        if len(audio) % HOP == 0:
            spec = spec[:-1]
        y = np.log10(np.maximum((spec ** 2) @ self.mel.T, 1e-10))
        y = y - np.cumsum(y, axis=0) / np.arange(1, len(y) + 1)[:, None]
        yp = np.pad(y, ((CONTEXT, CONTEXT), (0, 0)))
        spliced = np.concatenate([yp[i: i + len(y)] for i in range(2 * CONTEXT + 1)], axis=1)
        return spliced[::SUB].astype(np.float32)


def median_filter(x: np.ndarray, k: int) -> np.ndarray:
    """scipy.signal.medfilt(x, (k, 1)) for a [T, S] 0/1 array (zero padded)."""
    if k <= 1:
        return x
    h = k // 2
    xp = np.pad(x, ((h, h), (0, 0)))
    win = np.stack([xp[i: i + len(x)] for i in range(k)], 0)
    return np.median(win, axis=0)


def to_segments(probs: np.ndarray, threshold=0.5, median=11):
    act = median_filter((probs > threshold).astype(np.float32), median)
    segs = []
    for s in range(act.shape[1]):
        a = np.concatenate([[0], act[:, s], [0]])
        ch = np.flatnonzero(np.diff(a))
        for b, e in zip(ch[::2], ch[1::2]):
            segs.append((b * 0.1, e * 0.1, f"spk{s}"))
    return segs


def run_coreai(feat: np.ndarray, model: str, unit: str):
    from coreai_rt import CoreAIFunction

    fn = CoreAIFunction(LDIR / f"{model}.aimodel", unit)
    state_names = ["enc_kv", "enc_scale", "enc_conv", "cnn_buf", "dec_kv", "dec_scale"]
    state = {n: np.zeros([max(d, 1) for d in fn.inputs[n].shape], dtype=np.float32) for n in state_names}
    T, D = feat.shape
    probs, times = [], []
    zero = np.zeros((1, D), dtype=np.float32)
    for t in range(T + DELAY):
        f = feat[t: t + 1] if t < T else zero
        ingest = np.array([1.0 if t < T else 0.0], dtype=np.float32)
        decode = np.array([1.0 if t >= DELAY else 0.0], dtype=np.float32)
        t0 = time.perf_counter()
        out = fn(feat=f, ingest=ingest, decode=decode, **state)
        times.append(time.perf_counter() - t0)
        state = {n: out[f"new_{n}"] for n in state_names}
        if t >= DELAY:
            probs.append(out["probs"][0])
    return np.stack(probs), times, fn.load_s


def run_torch(feat: np.ndarray, ckpt: str):
    import torch

    from ls_eend_models import LSEENDStep, STATE_NAMES, load_original

    model, cfg = load_original(ckpt)
    step = LSEENDStep(model, cfg["data"]["max_speakers"] + 2).eval()
    st = step.init_state()
    T, D = feat.shape
    probs, times = [], []
    with torch.no_grad():
        for t in range(T + DELAY):
            f = torch.from_numpy(feat[t: t + 1]) if t < T else torch.zeros(1, D)
            t0 = time.perf_counter()
            o = step(f, *[st[n] for n in STATE_NAMES], torch.tensor([float(t < T)]),
                     torch.tensor([float(t >= DELAY)]))
            times.append(time.perf_counter() - t0)
            st = dict(zip(STATE_NAMES, o[2:]))
            if t >= DELAY:
                probs.append(o[1][0].numpy())
    return np.stack(probs), times, 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="ls_eend_dih3_step_fp16")
    ap.add_argument("--unit", default="cpu")
    ap.add_argument("--torch", action="store_true")
    ap.add_argument("--ckpt", default="dih3")
    ap.add_argument("--median", type=int, default=11)
    args = ap.parse_args()
    audio = load_wav(args.name, sr=SR)
    t0 = time.perf_counter()
    feat = Frontend()(audio)
    fe_s = time.perf_counter() - t0
    if args.torch:
        probs, times, load_s = run_torch(feat, args.ckpt)
        tag = f"torch_{args.ckpt}"
    else:
        probs, times, load_s = run_coreai(feat, args.model, args.unit)
        tag = f"coreai_{args.model}_{args.unit}"
    rttm = LDIR / "rttm" / f"{args.name}.{tag}.rttm"
    write_rttm(rttm, args.name, to_segments(probs, median=args.median))
    np.save(CACHE / "ls_eend" / f"{args.name}.{tag}.probs.npy", probs)
    t = np.array(times[1:]) * 1e3
    dur = len(audio) / SR
    emit({"name": args.name, "tag": tag, "frames": int(len(probs)), "load_s": load_s,
          "frontend_s": fe_s, "step_ms": {"median": float(np.median(t)), "p95": float(np.percentile(t, 95)),
                                          "max": float(t.max())},
          "rtfx": dur / (fe_s + sum(times)), "rttm": str(rttm.relative_to(OUT.parent))})


if __name__ == "__main__":
    main()
