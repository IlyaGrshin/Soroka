"""Shared bits for Smart Turn v3.2 (pipecat-ai/smart-turn-v3, BSD-2-Clause) → Core ML (coreml/export.py).

Model (pipecat-ai/smart-turn `train.py: SmartTurnV3Model`):
  Whisper-tiny encoder (4 layers, d=384, 6 heads, 80 mels, max_source_positions=400)
  → attention pooling (Linear 384→256, tanh, Linear 256→1, softmax over time)
  → classifier (Linear 384→256, LayerNorm, GELU, Linear 256→64, GELU, Linear 64→1) → sigmoid.
Input: log-mel [1, 80, 800] of the LAST 8 s of audio (zero-padded at the START), computed by
`WhisperFeatureExtractor(chunk_length=8)` with `do_normalize=True` (waveform zero-mean/unit-var
over the whole padded 8 s window), i.e. Whisper log-mel: n_fft 400, hop 160, reflect-centered
STFT, power 2, slaney mel 80 bins, last frame dropped, log10(max(x, 1e-10)), floor at max − 8,
(x + 4) / 4.

HF ships ONNX only (fp32 `-gpu`, int8 `-cpu`): the PyTorch module is rebuilt here and its weights
are taken from the fp32 ONNX graph (`extract_weights.py`, run in the onnxruntime venv).
"""

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
# Reference inputs (ONNX, weights_fp32.npz, reference.npz) live here; override with SMART_TURN_OUT.
OUT = Path(os.environ.get("SMART_TURN_OUT", ROOT / "out"))
BENCH_DATA = Path(os.environ.get("SOROKA_BENCH_DATA", ROOT.parents[2] / "Bench" / "data"))

REPO = "pipecat-ai/smart-turn-v3"
VERSION = "v3.2"
ONNX_FP32 = f"smart-turn-{VERSION}-gpu.onnx"
ONNX_INT8 = f"smart-turn-{VERSION}-cpu.onnx"
SAMPLE_RATE = 16000
WINDOW_SECONDS = 8
WINDOW = WINDOW_SECONDS * SAMPLE_RATE  # 128000
N_MELS = 80
FRAMES = 800
MODEL_STEM = "smart_turn_v3_2"


def last_window(audio: np.ndarray) -> np.ndarray:
    """Reference `truncate_audio_to_last_n_seconds`: keep the last 8 s, zero-pad at the start."""
    audio = audio.astype(np.float32)
    if len(audio) >= WINDOW:
        return audio[-WINDOW:]
    return np.pad(audio, (WINDOW - len(audio), 0))


def log_mel(audio: np.ndarray, filters: np.ndarray) -> np.ndarray:
    """numpy re-implementation of the reference front end (float64 STFT, like HF's numpy path)."""
    x = last_window(audio).astype(np.float64)
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    pad = 200
    x = np.pad(x, (pad, pad), mode="reflect")
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)  # periodic Hann
    frames = 1 + (len(x) - 400) // 160
    idx = np.arange(400)[None, :] + 160 * np.arange(frames)[:, None]
    spec = np.fft.rfft(x[idx] * window, n=400)
    power = np.abs(spec) ** 2  # [frames, 201]
    mel = filters.astype(np.float64) @ power.T  # [80, frames]
    mel = mel[:, :-1]
    logm = np.log10(np.maximum(mel, 1e-10))
    logm = np.maximum(logm, logm.max() - 8.0)
    return ((logm + 4.0) / 4.0).astype(np.float32)


def load_filters() -> np.ndarray:
    return np.fromfile(OUT / "mel_filters.f32", dtype="<f4").reshape(N_MELS, 201)


def test_clips() -> dict[str, np.ndarray]:
    """TTS clips + prefixes (incomplete phrases) + silence/noise edge cases."""
    import soundfile as sf

    clips = {}
    tts = BENCH_DATA / "tts"
    for path in sorted(tts.glob("*.wav")):
        if path.stem.startswith("call_"):
            continue
        audio, sr = sf.read(path, dtype="float32")
        assert sr == SAMPLE_RATE
        clips[path.stem] = audio
        clips[path.stem + "_cut60"] = audio[: int(len(audio) * 0.6)]  # mid-phrase prefix
    rng = np.random.default_rng(0)
    clips["silence"] = np.zeros(SAMPLE_RATE * 2, np.float32)
    clips["noise"] = (rng.standard_normal(SAMPLE_RATE * 3) * 0.01).astype(np.float32)
    return clips
