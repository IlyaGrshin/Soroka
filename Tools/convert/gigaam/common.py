"""Shared helpers: model loading, reference front-end, export wrapper, CTC decoding."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / ".cache"
OUT = ROOT / "out"
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))

REPO_ID = "ai-sage/GigaAM-v3"
REVISION = "e2e_ctc"
MODEL_STEM = "gigaam_v3_e2e_ctc"
VARIANTS = ("fp16", "int8", "int4", "pal4", "fp16_ane")
# fp16_ane: static-shape copies of the fp16 graph (ANE needs static shapes), one function
# per bucket `main_s<secs>`; pad audio with zeros up to the bucket length.
ANE_BUCKETS_S = (5, 10, 15, 20, 30)


def bucket_frames(seconds: int) -> int:
    return 1 + (seconds * SAMPLE_RATE - WIN_LENGTH) // HOP_LENGTH

# Front-end constants (mirrors config.json `preprocessor` + torchaudio defaults).
SAMPLE_RATE = 16000
N_FFT = 320
WIN_LENGTH = 320
HOP_LENGTH = 160
N_MELS = 64
LOG_CLAMP_MIN = 1e-9
LOG_CLAMP_MAX = 1e9


def load_asr(revision: str = REVISION):
    """Return (GigaAMASR nn.Module in eval mode, snapshot dir) for checkpoint `revision`.

    The HF repo ships `modeling_gigaam.py` as remote code; transformers' AutoModel
    refuses to load it because a lazily-imported optional dep (pyannote) is missing,
    so we import the module directly and build the model with hydra like AutoModel does.
    """
    from huggingface_hub import snapshot_download
    from hydra.utils import instantiate

    snap = snapshot_download(REPO_ID, revision=revision)
    if snap not in sys.path:
        sys.path.insert(0, snap)
    import modeling_gigaam  # noqa: F401  (hydra resolves `modeling_gigaam.*` targets)

    cfg = json.loads(Path(snap, "config.json").read_text())["cfg"]["model"]
    cfg["cfg"]["decoding"]["model_path"] = str(Path(snap, "tokenizer.model"))
    asr = instantiate(cfg, _recursive_=False)
    state = torch.load(Path(snap, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    asr.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
    asr.eval()
    asr.encoder.pos_enc.extend_pe(asr.encoder.pos_emb_max_len, torch.device("cpu"))
    return asr, Path(snap)


class EncoderCTC(nn.Module):
    """features [1, 64, T] (log-mel) -> CTC log-probs [1, T', 257], T' = ceil(ceil(T/2)/2).

    Batch-1 re-implementation of `ConformerEncoder.forward` + `CTCHead`: with a single
    utterance there is no padding, so the length input and the pad/attention masks
    (which only zero padded frames) are dropped. Everything else reuses the original
    submodules unchanged.
    """

    def __init__(self, asr):
        super().__init__()
        self.pre_encode = asr.encoder.pre_encode.conv
        self.layers = asr.encoder.layers
        self.head = asr.head
        pe = asr.encoder.pos_enc.pe  # [2*L, 1, 1, d_k]: cos rows then sin rows
        half = pe.shape[0] // 2
        self.register_buffer("cos", pe[:half].clone(), persistent=False)
        self.register_buffer("sin", pe[half:].clone(), persistent=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.pre_encode(features).transpose(1, 2)  # [1, T', 768]
        t = x.shape[1]
        pos = [self.cos[:t], self.sin[:t]]
        for layer in self.layers:
            x = layer(x, pos, None, None)
        return self.head(x.transpose(1, 2))


def encoder_frames(mel_frames: int) -> int:
    for _ in range(2):  # two stride-2, kernel-5, pad-2 convs
        mel_frames = (mel_frames - 1) // 2 + 1
    return mel_frames


# ---------------------------------------------------------------- front-end ----

def frontend_arrays(asr) -> tuple[np.ndarray, np.ndarray]:
    """(window [320], mel filterbank [n_mels, n_fft/2+1]) exactly as stored in the
    checkpoint. NB: they are NOT the textbook float32 values: the checkpoint holds them
    rounded to bfloat16 (e.g. window peak 0.99609375 and flat 1.0 plateau), and the model
    was trained with these, so the Swift side should load the exported files verbatim."""
    mel = asr.preprocessor.featurizer[0]
    return (mel.spectrogram.window.numpy().astype(np.float32),
            mel.mel_scale.fb.numpy().T.astype(np.float32).copy())


def load_frontend_arrays() -> tuple[np.ndarray, np.ndarray]:
    window = np.fromfile(OUT / "window.f32", dtype="<f4")
    fb = np.fromfile(OUT / "mel_filters.f32", dtype="<f4").reshape(N_MELS, N_FFT // 2 + 1)
    return window, fb


def log_mel(audio: np.ndarray, window: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """Reference numpy front-end (what Swift must reproduce). audio: float32 mono 16 kHz
    in [-1, 1]. Returns [n_mels, T] with T = 1 + (len - 320) // 160 (no centering/padding)."""
    audio = np.asarray(audio, dtype=np.float32)
    n_frames = 1 + (len(audio) - WIN_LENGTH) // HOP_LENGTH
    idx = np.arange(WIN_LENGTH)[None, :] + HOP_LENGTH * np.arange(n_frames)[:, None]
    frames = audio[idx] * window
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=-1)) ** 2  # [T, 161]
    mel = fb @ power.T  # [64, T]
    return np.log(np.clip(mel, LOG_CLAMP_MIN, LOG_CLAMP_MAX)).astype(np.float32)


def torch_log_mel(asr, audio: np.ndarray) -> np.ndarray:
    """Original torchaudio front-end from the checkpoint (for cross-checking)."""
    with torch.inference_mode():
        x = torch.from_numpy(np.asarray(audio, dtype=np.float32))[None]
        return asr.preprocessor.featurizer(x)[0].numpy()


# ---------------------------------------------------------------- decoding ----

def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences (strings or word lists)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load_vocab() -> dict:
    return json.loads((OUT / "vocab.json").read_text())


def ctc_greedy(log_probs: np.ndarray, vocab: dict) -> str:
    """log_probs [T', V] -> text. Collapse repeats, drop blanks, join pieces, '▁' -> ' '."""
    ids = log_probs.argmax(-1)
    blank = vocab["blank_id"]
    pieces = vocab["pieces"]
    out, prev = [], -1
    for i in ids:
        if i != prev and i != blank:
            out.append(pieces[i])
        prev = i
    return "".join(out).replace(vocab["space_marker"], " ").strip()
