"""Shared helpers: model specs, weight loading, reference front-end, NeMo buffered-streaming windows, vocab, greedy
TDT/RNN-T decoding."""

from __future__ import annotations

import json
import os
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("PARAKEET_CACHE", ROOT / ".cache"))  # e.g. the main checkout's, from a worktree
OUT = Path(os.environ.get("PARAKEET_OUT", ROOT / "out"))
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))

from fastconformer import ModelConfig, Transducer, load_hf_state, load_nemo_state  # noqa: E402

SAMPLE_RATE = 16000
N_FFT, WIN_LENGTH, HOP_LENGTH, N_MELS = 512, 400, 160, 128
PREEMPH = 0.97
LOG_GUARD = 2.0 ** -24
NORM_EPS = 1e-5
MAX_SYMBOLS = 10


@dataclass(frozen=True)
class Spec:
    key: str                 # out/<key>/, file stem
    stem: str
    repo: str
    kind: str                # "hf" | "nemo"
    cfg: ModelConfig
    license: str
    streaming: bool


SPECS = {
    "ultra": Spec(
        key="parakeet_ultra", stem="parakeet_ultra", repo="moondream/parakeet-ultra", kind="hf",
        cfg=ModelConfig(xscale=False, bias=False, vocab_size=8192, durations=[0, 1, 2, 3, 4]),
        license="CC-BY-4.0", streaming=False),
    "unified": Spec(
        key="parakeet_unified_en", stem="parakeet_unified_en", repo="nvidia/parakeet-unified-en-0.6b",
        kind="nemo", cfg=ModelConfig(xscale=True, bias=True, vocab_size=1024, durations=[]),
        license="NVIDIA Open Model License", streaming=True),
}

# Streaming geometries (encoder frames of 80 ms): name -> (left, chunk, right). Latency = chunk + right.
STREAM_CONTEXTS = {
    "560ms": (70, 2, 5),   # NVIDIA card: 5.6 s left, 0.16 s chunk, 0.40 s right
    "160ms": (70, 1, 1),   # 5.6 / 0.08 / 0.08
    "1120ms": (70, 7, 7),  # 5.6 / 0.56 / 0.56
}


def snapshot(repo: str) -> Path:
    from huggingface_hub import snapshot_download
    allow = ["*.json", "*.safetensors"] if not repo.startswith("nvidia/parakeet-unified") else ["*.nemo", "*.json"]
    return Path(snapshot_download(repo, allow_patterns=allow))


def nemo_dir(spec: Spec) -> Path:
    d = CACHE / "unified_nemo"
    if not (d / "model_weights.ckpt").exists():
        d.mkdir(parents=True, exist_ok=True)
        nemo = next(snapshot(spec.repo).glob("*.nemo"))
        with tarfile.open(nemo) as tf:
            tf.extractall(d)
    return d


def raw_state(spec: Spec) -> dict:
    if spec.kind == "hf":
        from safetensors.torch import load_file
        return load_file(snapshot(spec.repo) / "model.safetensors")
    return torch.load(nemo_dir(spec) / "model_weights.ckpt", map_location="cpu", weights_only=True)


def load_model(spec: Spec) -> Transducer:
    model = Transducer(spec.cfg)
    sd = raw_state(spec)
    ignored = (load_hf_state if spec.kind == "hf" else load_nemo_state)(model, sd)
    if ignored:
        print(f"[{spec.key}] ignored checkpoint tensors: {sorted({k.rsplit('.', 1)[0] for k in ignored})}")
    return model.eval()


# ----------------------------------------------------------------- front-end ----

def frontend_arrays(spec: Spec) -> tuple[np.ndarray, np.ndarray]:
    """(window [400] hann symmetric, mel filterbank [128, 257]) as used by the checkpoint."""
    if spec.kind == "nemo":
        sd = torch.load(nemo_dir(spec) / "model_weights.ckpt", map_location="cpu", weights_only=True, mmap=True)
        win = sd["preprocessor.featurizer.window"].numpy().astype(np.float32)
        fb = sd["preprocessor.featurizer.fb"][0].numpy().astype(np.float32)
    else:
        import librosa  # what transformers' ParakeetFeatureExtractor (and NeMo) use
        win = torch.hann_window(WIN_LENGTH, periodic=False).numpy().astype(np.float32)
        fb = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=0.0,
                                 fmax=SAMPLE_RATE / 2, norm="slaney").astype(np.float32)
    return win, fb


def log_mel(audio: np.ndarray, window: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """Reference numpy front-end == what Swift must do. audio float32 mono 16 kHz in [-1, 1].
    Returns normalized log-mel [128, N // 160] (only the valid frames)."""
    x = np.asarray(audio, dtype=np.float64)
    n = len(x)
    x = np.concatenate([x[:1], x[1:] - PREEMPH * x[:-1]])
    x = np.pad(x, (N_FFT // 2, N_FFT // 2))  # center=True, zero ("constant") padding
    win = np.zeros(N_FFT)
    off = (N_FFT - WIN_LENGTH) // 2
    win[off:off + WIN_LENGTH] = window
    n_valid = n // HOP_LENGTH
    idx = np.arange(N_FFT)[None, :] + HOP_LENGTH * np.arange(n_valid)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * win, n=N_FFT, axis=-1)) ** 2  # [T, 257]
    mel = np.log(fb.astype(np.float64) @ spec.T + LOG_GUARD)  # [128, T]
    mean = mel.mean(axis=1, keepdims=True)
    std = np.sqrt(((mel - mean) ** 2).sum(axis=1, keepdims=True) / max(n_valid - 1, 1))
    return ((mel - mean) / (std + NORM_EPS)).astype(np.float32)


def encoder_frames(mel_frames: int) -> int:
    for _ in range(3):
        mel_frames = (mel_frames - 1) // 2 + 1
    return mel_frames


F = 1280  # samples per encoder frame (8 mel hops of 160)


def stream_windows(audio: np.ndarray, left: int, chunk: int, right: int):
    """NeMo StreamingBatchedAudioBuffer + speech_to_text_streaming_infer_rnnt loop (batch 1).
    Yields (window_samples, left_frames, n_decode_frames or None for 'to the end')."""
    n = len(audio)
    exp_total = (left + chunk + right) * F
    l = c = r = 0
    buf = np.zeros(0, np.float32)
    left_s, right_s = 0, min((chunk + right) * F, n)
    while left_s < n:
        add = audio[left_s:right_s]
        is_last = right_s >= n
        buf = np.concatenate([buf, add])
        l += c
        c = 0
        r += len(add)
        if is_last:
            c, r = r, 0
        elif r > chunk * F:
            c = chunk * F
            r -= chunk * F
        extra = max(l + c + r - exp_total, 0)
        l -= extra
        if extra:
            buf = buf[extra:]
        yield buf.copy(), l // F, (None if is_last else c // F)
        left_s = right_s
        right_s = min(right_s + chunk * F, n)


# ------------------------------------------------------------------ vocab ----

def build_vocab(spec: Spec) -> dict:
    if spec.kind == "hf":
        tok = json.loads((snapshot(spec.repo) / "tokenizer.json").read_text())
        v = tok["model"]["vocab"]
        pieces = [p for p, _ in sorted(v.items(), key=lambda kv: kv[1])]
        special = sorted(a["id"] for a in tok["added_tokens"] if re.fullmatch(r"<.*>", a["content"]))
    else:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(next(nemo_dir(spec).glob("*_tokenizer.model"))))
        pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
        special = [i for i, p in enumerate(pieces) if re.fullmatch(r"<.*>", p)]
    assert len(pieces) == spec.cfg.vocab_size, (len(pieces), spec.cfg.vocab_size)
    vocab = {
        "pieces": pieces,
        "blank_id": spec.cfg.blank_id,
        "word_boundary": "▁",
        "special_ids": special,
        "detokenize": "concatenate pieces of emitted non-blank ids (skip special_ids), replace '▁' "
                      "with ' ', strip. Pieces may also be byte-fallback '<0xNN>' (none emitted in practice).",
    }
    if spec.cfg.durations:
        vocab["durations"] = list(spec.cfg.durations)
    return vocab


def detokenize(ids: list[int], vocab: dict) -> str:
    special = set(vocab["special_ids"])
    pieces = vocab["pieces"]
    return "".join(pieces[i] for i in ids if i not in special).replace(vocab["word_boundary"], " ").strip()


# ------------------------------------------------------------------ decoding ----

def greedy_decode(enc: np.ndarray, dec_step, joint, blank: int, durations: list[int],
                  state=None, max_symbols: int = MAX_SYMBOLS):
    """Greedy TDT (durations non-empty) or RNN-T decoding, NeMo semantics.

    enc: [T', H] projected encoder frames. dec_step(token, h, c) -> (dec_out, h, c);
    joint(enc_frame, dec_out) -> logits [V+1(+n_dur)]. `state` = (dec_out, h, c, t_offset) carried
    across streaming chunks (t_offset = frames the last duration jumped past the chunk end).
    Returns (token ids, state)."""
    if state is None:
        h = np.zeros((2, 1, 640), np.float32)
        c = np.zeros_like(h)
        dec_out, h, c = dec_step(blank, h, c)  # SOS == blank (zero embedding), zero state
        t = 0
    else:
        dec_out, h, c, t = state
    n_vocab = blank + 1
    out: list[int] = []
    symbols = 0
    T = enc.shape[0]
    while t < T:
        logits = joint(enc[t], dec_out)
        k = int(np.argmax(logits[:n_vocab]))
        if durations:
            d = durations[int(np.argmax(logits[n_vocab:]))]
            if k != blank:
                out.append(k)
                dec_out, h, c = dec_step(k, h, c)
                symbols += 1
            if k == blank and d == 0:
                d = 1
            if symbols >= max_symbols and d == 0:
                d = 1
            if d > 0:
                symbols = 0
            t += d
        else:
            if k == blank or symbols >= max_symbols:
                t += 1
                symbols = 0
            else:
                out.append(k)
                dec_out, h, c = dec_step(k, h, c)
                symbols += 1
    return out, (dec_out, h, c, t - T)


# ------------------------------------------------------------------ metrics ----

def normalize_text(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s']", " ", text)
    return " ".join(text.split())


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer_wer(hyps: list[str], refs: list[str]) -> tuple[float, float]:
    h = [normalize_text(x) for x in hyps]
    r = [normalize_text(x) for x in refs]
    cer = sum(edit_distance(a, b) for a, b in zip(h, r)) / max(1, sum(len(b) for b in r))
    wer = sum(edit_distance(a.split(), b.split()) for a, b in zip(h, r)) / max(1, sum(len(b.split()) for b in r))
    return cer, wer
