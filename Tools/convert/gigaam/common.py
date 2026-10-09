"""Shared GigaAM-v3 helpers: paths, front-end constants and the numpy reference front end (what Swift reproduces).

The e2e_ctc export helpers (encoder wrapper, CTC decoding) went with the Core AI exporter in 0.2.5; rnnt_common.py has
the e2e_rnnt model code."""

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("GIGAAM_CACHE", ROOT.parent / ".cache"))  # e.g. the main checkout's, from a worktree
OUT = Path(os.environ.get("GIGAAM_OUT", ROOT / "out"))
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))

REPO_ID = "ai-sage/GigaAM-v3"
ANE_BUCKETS_S = (5, 10, 15, 20, 30)  # static encoder buckets (seconds): the Neural Engine needs static shapes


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
