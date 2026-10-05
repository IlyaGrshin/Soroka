"""numpy blueprint of the Swift `NemotronDiarizer`: NeMo log-mel front-end, feature stacking, and the streaming
Sortformer bookkeeping (Arrival-Order Speaker Cache + FIFO, port of NeMo `SortformerModules.streaming_update` /
HF `Nemotron3DiarizationSpeakerCache`) around a static-shape step function.

Backends for the step: `torch` (nd_model.Step, fp32) or a Core AI asset (`--asset`, in-process; run it through
`parity.py`, which isolates every Core AI process).
"""

from __future__ import annotations

import math

import numpy as np

from common import CONFIGS, HOP, N_SPK, SUB

N_FFT, WIN, N_MELS, PREEMPH, LOG_GUARD = 512, 400, 128, 0.97, 2.0 ** -24
D_MODEL = 512


# ------------------------------------------------------------------ front-end ----

def log_mel(audio: np.ndarray, window: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """NeMo AudioToMelSpectrogramPreprocessor (normalize=NA, no dither in eval) → [n_valid, 128], n_valid = N // 160."""
    x = np.asarray(audio, dtype=np.float64)
    x = np.concatenate([x[:1], x[1:] - PREEMPH * x[:-1]])
    x = np.pad(x, (N_FFT // 2, N_FFT // 2))
    win = np.zeros(N_FFT)
    off = (N_FFT - WIN) // 2
    win[off:off + WIN] = window
    n_valid = len(audio) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_valid)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * win, n=N_FFT, axis=-1)) ** 2
    return np.log(spec @ fb.astype(np.float64).T + LOG_GUARD).astype(np.float32)


def stack_embed(mel: np.ndarray, w: np.ndarray) -> np.ndarray:
    """[T, 128] → [ceil(T/8), 512]; the last partial group is zero-padded (NeMo pads features with 0)."""
    t = mel.shape[0]
    pad = -t % SUB
    m = np.concatenate([mel, np.zeros((pad, mel.shape[1]), mel.dtype)]) if pad else mel
    return (m.reshape(-1, SUB * mel.shape[1]).astype(np.float32) @ w.T.astype(np.float32)).astype(np.float32)


# ------------------------------------------------------------------ speaker cache ----

class SpeakerCache:
    def __init__(self, config: str, silence: np.ndarray, threshold=0.25, boost_latest=0.05, sil_frames=1,
                 strong=0.75, weak=1.5, min_pos=0.5):
        self.cache_len, self.fifo_len, self.chunk, self.rc, self.period = CONFIGS[config]
        budget = self.cache_len // N_SPK - sil_frames
        self.min_pos = math.floor(budget * min_pos)
        self.n_strong = math.floor(budget * strong)
        self.n_weak = math.floor(budget * weak)
        self.threshold, self.boost_latest, self.sil_frames = threshold, boost_latest, sil_frames
        self.silence = silence.astype(np.float32)
        self.cache = np.zeros((0, D_MODEL), np.float32)
        self.cache_probs = np.zeros((0, N_SPK), np.float32)
        self.fifo = np.zeros((0, D_MODEL), np.float32)
        self.compressed = False

    def context(self) -> np.ndarray:
        return np.concatenate([self.cache, self.fifo])

    def update(self, seq: np.ndarray, probs10: np.ndarray, n_chunk: int, n_valid: int):
        """seq [L, 512] = [cache | fifo | chunk | rc]; probs10 [8L, 8]; frames ≥ n_valid are padding."""
        nc, nf = len(self.cache), len(self.fifo)
        probs = probs10.reshape(-1, SUB, N_SPK).mean(axis=1)
        probs[n_valid:] = 0
        start = nc + nf
        fifo = np.concatenate([self.fifo, seq[start:start + n_chunk]])
        n = len(fifo)
        popped = 0 if n <= self.fifo_len else min(max(self.period, n - self.fifo_len), n)
        if popped:
            fifo_probs = probs[nc:nc + n]
            stored = self.cache_probs[:nc] if self.compressed else probs[:nc]
            cache = np.concatenate([self.cache, fifo[:popped]])
            cache_probs = np.concatenate([stored, fifo_probs[:popped]])
            fifo = fifo[popped:]
            if len(cache) > self.cache_len:
                cache, cache_probs = self.compress(cache, cache_probs)
                self.compressed = True
            self.cache, self.cache_probs = cache, cache_probs
        self.fifo = fifo

    def scores(self, probs: np.ndarray) -> np.ndarray:
        p = probs.astype(np.float64)
        lp = np.log(np.maximum(p, self.threshold))
        lc = np.log(np.maximum(1.0 - p, self.threshold))
        s = lp - lc + lc.sum(axis=1, keepdims=True) - math.log(0.5)
        speech = p > 0.5
        s[~speech] = -np.inf
        pos = s > 0
        enough = pos.sum(axis=0, keepdims=True) >= self.min_pos
        s[~pos & speech & enough] = -np.inf
        return s

    @staticmethod
    def topk_desc(v: np.ndarray, k: int) -> np.ndarray:
        """Indices of the k largest values; ties → lower index first (deterministic, same rule in Swift)."""
        order = np.lexsort((np.arange(len(v)), -v))
        return order[:k]

    def compress(self, embeds, probs):
        f = len(probs)
        s = self.scores(probs)
        s[self.cache_len:] += self.boost_latest
        for k, boost in ((self.n_strong, -2.0 * math.log(0.5)), (self.n_weak, -math.log(0.5))):
            for j in range(N_SPK):
                idx = self.topk_desc(s[:, j], k)
                s[idx, j] += boost  # -inf stays -inf
        s = np.concatenate([s, np.full((self.sil_frames, N_SPK), np.inf)])
        fs = f + self.sil_frames
        flat = s.T.reshape(-1)
        top = self.topk_desc(flat, self.cache_len)
        sentinel = fs * N_SPK
        top = np.where(np.isneginf(flat[top]), sentinel, top)
        top = np.sort(top)
        frames = np.where(top == sentinel, f, np.minimum(top % fs, f))
        e = np.concatenate([embeds, self.silence[None]])
        p = np.concatenate([probs, np.zeros((1, N_SPK), probs.dtype)])
        return e[frames], p[frames]


# ------------------------------------------------------------------ driver ----

def run_stream(embeds: np.ndarray, config: str, step, silence: np.ndarray, n_static: int,
               trace: list | None = None) -> np.ndarray:
    """embeds [T_enc, 512] → speaker probabilities [8·T_enc, 8] at 10 ms.
    step(seq [1,N,512] f32, mask [1,N] f32) → probs [1, 8N, 8]."""
    sc = SpeakerCache(config, silence)
    c, rc = sc.chunk, sc.rc
    total = len(embeds)
    out = []
    for start in range(0, total, c):
        end = min(start + c, total)
        rcn = min(rc, total - end)
        ctx = sc.context()
        seq = np.concatenate([ctx, embeds[start:end + rcn]])
        n_valid = len(seq)
        assert n_valid <= n_static, (n_valid, n_static)
        x = np.zeros((1, n_static, D_MODEL), np.float32)
        x[0, :n_valid] = seq
        mask = np.zeros((1, n_static), np.float32)
        mask[0, :n_valid] = 1
        probs10 = np.asarray(step(x, mask), np.float32)[0, : n_valid * SUB]
        a = len(ctx) * SUB
        out.append(probs10[a:a + (end - start) * SUB])
        if trace is not None:
            trace.append((len(sc.cache), len(sc.fifo), end - start, rcn))
        sc.update(seq, probs10, end - start, n_valid)
    return np.concatenate(out) if out else np.zeros((0, N_SPK), np.float32)


def torch_step(n_static: int, sd):
    import torch

    from nd_model import Step

    m = Step(sd, n_static).eval()

    def f(x, mask):
        with torch.inference_mode():
            return m(torch.from_numpy(x), torch.from_numpy(mask)).numpy()
    return f
