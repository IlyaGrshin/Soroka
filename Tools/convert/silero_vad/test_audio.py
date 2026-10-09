"""The 278 s synthetic VAD parity mix (kept from the Core AI parity.py removed in 0.2.5; coreml_probe/parity.py uses it).

macOS `say` sentences (RU Milena, EN Samantha) + Bench/data/tts/*.wav, two shuffled passes, separated by silence,
white/brown noise and tones, a -60 dBFS noise floor and -30 dBFS white noise over the last third.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from common import CACHE, CONTEXT, INPUT_LEN, SAMPLE_RATE, WINDOW

BENCH_TTS = Path(__file__).resolve().parents[3] / "Bench" / "data" / "tts"
TTS = CACHE / "tts"
WINDOWS = CACHE / "parity_windows.npy"
SENTENCES = [
    ("Milena", "Привет! Сегодня мы проверяем детектор речи на коротких фразах."),
    ("Milena", "Встреча перенесена на пятнадцатое марта, в половине третьего."),
    ("Milena", "Пожалуйста, купи молоко, хлеб и два килограмма яблок."),
    ("Milena", "Нет. Да. Может быть."),
    ("Milena", "Искусственный интеллект меняет то, как мы работаем и учимся."),
    ("Samantha", "Hello there, this is a quick voice activity detection test."),
    ("Samantha", "The meeting has been moved to Thursday afternoon at three."),
    ("Samantha", "Yes. No. Maybe."),
    ("Samantha", "Please remember to bring the documents and your laptop charger."),
    ("Samantha", "Short pauses, long pauses, and noise should all be handled well."),
]


def tts(i: int, voice: str, text: str) -> np.ndarray:
    TTS.mkdir(parents=True, exist_ok=True)
    aiff, wav = TTS / f"s{i:02d}.aiff", TTS / f"s{i:02d}.wav"
    if not wav.exists():
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
                        str(aiff), str(wav)], check=True)
    return read(wav)


def read(path: Path) -> np.ndarray:
    a, sr = sf.read(path, dtype="float32")
    assert sr == SAMPLE_RATE and a.ndim == 1, path
    return a


def make_audio() -> np.ndarray:
    rng = np.random.default_rng(0)
    speech = [tts(i, v, t) for i, (v, t) in enumerate(SENTENCES)]
    speech += [read(p) for p in sorted(BENCH_TTS.glob("*.wav"))]
    speech = list(rng.permutation(np.array(speech, dtype=object))) * 2  # two passes
    sec = lambda s: int(s * SAMPLE_RATE)  # noqa: E731

    def noise(kind: str, dur: float, dbfs: float) -> np.ndarray:
        n = rng.standard_normal(sec(dur)).astype(np.float32)
        if kind == "brown":
            n = np.cumsum(n)
            n -= np.convolve(n, np.ones(801) / 801, mode="same")  # remove drift
        if kind == "tones":
            t = np.arange(sec(dur)) / SAMPLE_RATE
            n = sum(np.sin(2 * np.pi * f * t) for f in (220, 277, 330, 440)).astype(np.float32)
        return n / (np.sqrt(np.mean(n ** 2)) + 1e-9) * 10 ** (dbfs / 20)

    fillers = [
        lambda: np.zeros(sec(rng.uniform(0.3, 3.0)), np.float32),
        lambda: noise("white", rng.uniform(0.3, 2.0), -50),
        lambda: noise("white", rng.uniform(0.5, 2.0), rng.choice([-35, -25])),
        lambda: noise("brown", rng.uniform(0.5, 2.0), -30),
        lambda: noise("tones", 1.5, -25),
    ]
    parts = [np.zeros(sec(1.0), np.float32)]
    for i, s in enumerate(speech):
        parts.append(s)
        parts.append(fillers[i % len(fillers)]())
    audio = np.concatenate(parts)
    audio += noise("white", len(audio) / SAMPLE_RATE, -60)[: len(audio)]  # noise floor
    # Also speech under noise: overlay -30 dBFS white noise on the last third.
    third = len(audio) * 2 // 3
    audio[third:] += noise("white", (len(audio) - third) / SAMPLE_RATE + 1, -30)[: len(audio) - third]
    audio = np.clip(audio, -1, 1)
    return audio[: len(audio) // WINDOW * WINDOW].astype(np.float32)


def windows(audio: np.ndarray) -> np.ndarray:
    """[N, 576] model inputs: 64 samples of context (zeros first) + 512 new."""
    padded = np.concatenate([np.zeros(CONTEXT, np.float32), audio])
    n = len(audio) // WINDOW
    return np.stack([padded[i * WINDOW: i * WINDOW + INPUT_LEN] for i in range(n)])


def synth_audio() -> np.ndarray:
    """The mix as audio, from the cached windows (.cache/parity_windows.npy) or built and cached."""
    if not WINDOWS.exists():
        WINDOWS.parent.mkdir(parents=True, exist_ok=True)
        np.save(WINDOWS, windows(make_audio()))
    return np.load(WINDOWS).astype(np.float32)[:, CONTEXT:].reshape(-1)
