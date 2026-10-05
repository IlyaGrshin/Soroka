"""Parity + per-window latency of the exported Silero VAD .aimodel variants.

    uv run parity.py [--files fp16 int8 fp32 fp16_explicit ...] [--calls 1000] [--no-compute-units]

Test audio (~4.5 min, cached in .cache/): macOS TTS (Milena ru, Samantha en) +
Bench/data/tts/*.wav (read-only), separated by 0.3-3 s gaps of digital silence / low
hiss, plus white/brown noise bursts, a tone chord and a constant noise floor.

Reference = original `silero_vad.jit` (fp32, CPU) streamed with 512-sample windows.
Core AI   = .aimodel streamed the same way (64-sample context kept on the caller side).
Every Core AI configuration runs in its own subprocess (CoreAIRuntime aborts the
process on IOSurface exhaustion; see RESULTS.md). Non-CPU units are capped at 3000 calls.
Metrics: per-window |prob diff|, per-window decision agreement at 0.5, and speech
segments from silero's own `get_speech_timestamps_from_probs` (default params).
"""

import argparse
import asyncio
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions
from silero_vad.utils_vad import get_speech_timestamps_from_probs

from common import (
    CACHE, CONTEXT, INPUT_LEN, MODEL_STEM, OUT, SAMPLE_RATE, STATE_SHAPE, WINDOW,
    jit_probs, load_jit,
)

BENCH_TTS = Path(__file__).resolve().parents[3] / "Bench" / "data" / "tts"
TTS = CACHE / "tts"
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


class Runner:
    """Streams windows through a loaded Core AI function (stateful or explicit)."""

    def __init__(self, fn) -> None:
        self.fn = fn
        d = fn.desc
        self.stateful = bool(d.state_names)
        self.np_dtype = np.float16 if d.input_descriptor("audio").dtype == "float16" else np.float32
        self.reset()

    def reset(self) -> None:
        self.state = NDArray(np.zeros(STATE_SHAPE, self.np_dtype))

    async def __call__(self, x: NDArray) -> NDArray:
        if self.stateful:
            out = await self.fn({"audio": x}, state={"state": self.state})
        else:
            out = await self.fn({"audio": x, "state_in": self.state})
            self.state = out["state_out"]
        return out["prob"]

    async def probs(self, wins: np.ndarray) -> np.ndarray:
        self.reset()
        out = []
        for w in wins:
            x = NDArray(np.ascontiguousarray(w[None], dtype=self.np_dtype))
            out.append(float((await self(x)).numpy().reshape(-1)[0]))
        return np.array(out)

    async def latency(self, wins: np.ndarray, calls: int) -> tuple[float, float]:
        self.reset()
        xs = [NDArray(np.ascontiguousarray(w[None], dtype=self.np_dtype))
              for w in wins[:min(calls, 200)]]
        for x in xs[:20]:
            await self(x)
        times = []
        for i in range(calls):
            x = xs[i % len(xs)]
            t0 = time.perf_counter()
            await self(x)
            times.append(time.perf_counter() - t0)
        return statistics.median(times) * 1e6, float(np.percentile(times, 95)) * 1e6


def segments(probs: np.ndarray) -> list[tuple[int, int]]:
    ts = get_speech_timestamps_from_probs(list(map(float, probs)), sampling_rate=SAMPLE_RATE,
                                         audio_length_samples=len(probs) * WINDOW)
    return [(t["start"], t["end"]) for t in ts]


def seg_compare(ref: list, hyp: list, total: int) -> str:
    def mask(segs):
        m = np.zeros(total, bool)
        for s, e in segs:
            m[s:e] = True
        return m
    agree = float((mask(ref) == mask(hyp)).mean())
    shift = (max(max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(ref, hyp)) / SAMPLE_RATE
             * 1000 if len(ref) == len(hyp) and ref else float("nan"))
    return (f"segments {len(hyp)} vs ref {len(ref)}; sample-level agreement {agree:.4%}; "
            f"max boundary shift {shift:.0f} ms" + ("" if hyp != ref else " (identical)"))


def torch_latency(jit, wins: np.ndarray, calls: int) -> tuple[float, float]:
    import torch
    jit.reset_states()
    xs = [torch.from_numpy(w[CONTEXT:].copy()) for w in wins[:calls]]
    times = []
    with torch.inference_mode():
        for x in xs[:20]:
            jit(x, SAMPLE_RATE)
        for i in range(calls):
            t0 = time.perf_counter()
            jit(xs[i % len(xs)], SAMPLE_RATE)
            times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1e6, float(np.percentile(times, 95)) * 1e6


UNITS = ("cpu_only", "default", "pref_ane", "pref_gpu")
# The default/ANE/GPU specializations allocate IOSurface-backed outputs and leak one per
# call (CoreAIRuntime aborts with "Failed to allocate storage for NDArray ... ioSurface"
# after ~10-16k calls). Keep those runs well below that and isolate every Core AI
# configuration in its own subprocess so an abort can't take the whole run down.
MAX_CALLS_IOSURFACE = 3000
WINS_NPY = CACHE / "parity_windows.npy"


def check_descriptor(fn) -> None:
    d = fn.desc
    assert d.input_descriptor("audio").shape == [1, INPUT_LEN], d.input_descriptor("audio").shape
    names = d.state_names or [n for n in d.input_names if n == "state_in"]
    assert len(names) == 1, (d.input_names, d.state_names)
    sd = d.state_descriptor(names[0]) if d.state_names else d.input_descriptor(names[0])
    assert sd.shape == list(STATE_SHAPE) and sd.dtype == d.input_descriptor("audio").dtype
    assert d.output_descriptor("prob").shape == [1, 1]


async def worker(name: str, unit: str, calls: int, out: Path) -> None:
    import resource
    opts = {"default": None,
            "cpu_only": lambda: SpecializationOptions.cpu_only(),
            "pref_ane": lambda: SpecializationOptions.from_preferred_compute_unit_kind(
                ComputeUnitKind.neural_engine()),
            "pref_gpu": lambda: SpecializationOptions.from_preferred_compute_unit_kind(
                ComputeUnitKind.gpu())}[unit]
    path = OUT / f"{MODEL_STEM}_{name}.aimodel"
    t0 = time.perf_counter()
    model = (await AIModel.load(str(path)) if opts is None else
             await AIModel.load(str(path), specialization_options=opts()))
    fn = model.load_function("main")
    check_descriptor(fn)
    load_ms = (time.perf_counter() - t0) * 1000
    run = Runner(fn)
    wins = np.ascontiguousarray(np.load(WINS_NPY))
    if unit != "cpu_only":
        wins = wins[: MAX_CALLS_IOSURFACE - calls - 20]
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    probs = await run.probs(wins)
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    med, p95 = await run.latency(wins, calls)
    np.savez(out, probs=probs, load_ms=load_ms, med=med, p95=p95,
             rss_per_call=(rss1 - rss0) / len(wins))


async def main() -> None:
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+",
                    default=["fp16", "int8", "fp32", "fp16_explicit", "int8_explicit",
                             "fp32_explicit"])
    ap.add_argument("--units", nargs="+", default=list(UNITS), choices=UNITS)
    ap.add_argument("--calls", type=int, default=1000)
    ap.add_argument("--worker", nargs=3, metavar=("FILE", "UNIT", "OUT"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        name, unit, out = args.worker
        return await worker(name, unit, args.calls, Path(out))

    audio = make_audio()
    wins = windows(audio)
    np.save(WINS_NPY, wins)
    print(f"test audio: {len(audio) / SAMPLE_RATE:.1f} s, {len(wins)} windows of 32 ms")

    jit = load_jit()
    ref = jit_probs(jit, audio).numpy()
    ref_segs = segments(ref)
    speech_frac = sum(e - s for s, e in ref_segs) / len(audio)
    print(f"reference (silero_vad.jit fp32): {len(ref_segs)} segments, "
          f"{speech_frac:.1%} speech; windows >0.5: {(ref > 0.5).mean():.1%}")
    med, p95 = torch_latency(jit, wins, args.calls)
    print(f"  torch JIT CPU per-window latency: median {med:.0f} us, p95 {p95:.0f} us")

    for name in args.files:
        path = OUT / f"{MODEL_STEM}_{name}.aimodel"
        if not path.exists():
            print(f"\n[skip] {path.name} missing")
            continue
        print(f"\n=== {path.name} ===")
        for unit in args.units:
            res = CACHE / f"parity_{name}_{unit}.npz"
            res.unlink(missing_ok=True)
            p = subprocess.run([sys.executable, __file__, "--calls", str(args.calls),
                                "--worker", name, unit, str(res)],
                               capture_output=True, text=True)
            if p.returncode != 0 or not res.exists():
                tail = (p.stderr.strip().splitlines() or ["?"])[-1]
                print(f"  [{unit:>8}] FAILED (exit {p.returncode}): {tail[:200]}")
                continue
            r = np.load(res)
            probs = r["probs"]
            n = len(probs)
            diff = np.abs(probs - ref[:n])
            agree = ((probs > 0.5) == (ref[:n] > 0.5)).mean()
            print(f"  [{unit:>8}] load {float(r['load_ms']):6.0f} ms | latency median "
                  f"{float(r['med']):5.0f} us, p95 {float(r['p95']):5.0f} us | "
                  f"{n} windows: max|diff| {diff.max():.4f} mean {diff.mean():.5f} | "
                  f"window@0.5 agree {agree:.3%} | maxRSS growth "
                  f"{float(r['rss_per_call']):.0f} B/call")
            print(f"             {seg_compare(segments(ref[:n]), segments(probs), n * WINDOW)}")


if __name__ == "__main__":
    asyncio.run(main())
