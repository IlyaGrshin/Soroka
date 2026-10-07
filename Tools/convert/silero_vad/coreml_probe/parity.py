"""Probe: parity + per-window latency of the Core ML Silero VAD packages (Python MLModel).

    uv run parity.py [--variants fp32 fp16 ...] [--units cpu ane gpu all] [--calls 2000]

Audio: (a) the same 278 s synthetic mix ../parity.py built (../.cache/parity_windows.npy:
TTS + Bench/data/tts + silence/noise/tones), and (b) real speech: 8 FLEURS ru + 8 FLEURS en
clips from Bench/manifests plus Bench/data/tts/call_mic.wav, joined with 1 s of silence.
Reference = original silero_vad.jit (fp32, CPU), streamed in 512-sample windows.
Every (variant, unit) runs in its own subprocess so load/compile caches don't mix.
"""

import argparse
import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import CONTEXT, INPUT_LEN, SAMPLE_RATE, STATE_SHAPE, WINDOW, jit_probs, load_jit  # noqa: E402

REPO = HERE.parents[3]
OUT = HERE / "out"
CACHE = OUT / "cache"
UNITS = {"cpu": "CPU_ONLY", "ane": "CPU_AND_NE", "gpu": "CPU_AND_GPU", "all": "ALL"}


def real_audio() -> np.ndarray:
    man = REPO / "Bench" / "manifests"
    paths = []
    for name in ("fleurs_ru_test_100.jsonl", "fleurs_en_test_100.jsonl"):
        rows = [json.loads(l) for l in (man / name).read_text().splitlines()[:8]]
        paths += [(man / r["audio"]).resolve() for r in rows]
    paths.append(REPO / "Bench" / "data" / "tts" / "call_mic.wav")
    parts = [np.zeros(SAMPLE_RATE, np.float32)]
    for p in paths:
        a, sr = sf.read(p, dtype="float32")
        assert sr == SAMPLE_RATE and a.ndim == 1, p
        parts += [a, np.zeros(SAMPLE_RATE, np.float32)]
    a = np.concatenate(parts)
    return a[: len(a) // WINDOW * WINDOW]


def windows(audio: np.ndarray) -> np.ndarray:
    padded = np.concatenate([np.zeros(CONTEXT, np.float32), audio])
    return np.stack([padded[i * WINDOW: i * WINDOW + INPUT_LEN] for i in range(len(audio) // WINDOW)])


def segments(probs):
    from silero_vad.utils_vad import get_speech_timestamps_from_probs
    ts = get_speech_timestamps_from_probs(list(map(float, probs)), sampling_rate=SAMPLE_RATE,
                                         audio_length_samples=len(probs) * WINDOW)
    return [(t["start"], t["end"]) for t in ts]


def seg_compare(ref, hyp, total) -> str:
    def mask(segs):
        m = np.zeros(total, bool)
        for s, e in segs:
            m[s:e] = True
        return m
    agree = float((mask(ref) == mask(hyp)).mean())
    shift = (max(max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(ref, hyp)) / SAMPLE_RATE
             * 1000 if len(ref) == len(hyp) and ref else float("nan"))
    return (f"segs {len(hyp)}/{len(ref)}, sample agree {agree:.4%}, max shift {shift:.0f} ms"
            + (" (identical)" if hyp == ref else ""))


def worker(variant: str, unit: str, calls: int, out: Path) -> None:
    import coremltools as ct
    pkg = OUT / f"silero_vad_v6_{variant}.mlpackage"
    t0 = time.perf_counter()
    m = ct.models.MLModel(str(pkg), compute_units=getattr(ct.ComputeUnit, UNITS[unit]))
    load_ms = (time.perf_counter() - t0) * 1000
    res = {"load_ms": load_ms}
    for key in ("synth", "real"):
        wins = np.load(CACHE / f"{key}_windows.npy").astype(np.float32)
        state = np.zeros(STATE_SHAPE, np.float32)
        probs = np.empty(len(wins), np.float32)
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        for i, w in enumerate(wins):
            o = m.predict({"audio": w[None], "state_in": state})
            probs[i] = o["prob"].reshape(-1)[0]
            state = o["state_out"].astype(np.float32)
        res[f"{key}_rss_per_call"] = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) / len(wins)
        np.save(out.with_name(out.stem + f"_{key}.npy"), probs)
    wins = np.load(CACHE / "synth_windows.npy").astype(np.float32)[:200]
    xs = [w[None].copy() for w in wins]
    state = np.zeros(STATE_SHAPE, np.float32)
    for x in xs[:50]:
        state = m.predict({"audio": x, "state_in": state})["state_out"]
    t = []
    for i in range(calls):
        t0 = time.perf_counter()
        state = m.predict({"audio": xs[i % len(xs)], "state_in": state})["state_out"]
        t.append(time.perf_counter() - t0)
    res["med_us"] = statistics.median(t) * 1e6
    res["p95_us"] = float(np.percentile(t, 95)) * 1e6
    out.write_text(json.dumps(res))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+",
                    default=["fp32", "fp16", "pal8", "pal6", "pal8_all", "pal6_all", "unique6"])
    ap.add_argument("--units", nargs="+", default=list(UNITS), choices=list(UNITS))
    ap.add_argument("--calls", type=int, default=2000)
    ap.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args.worker[0], args.worker[1], args.calls, Path(args.worker[2]))

    CACHE.mkdir(parents=True, exist_ok=True)
    synth = np.load(HERE.parent / ".cache" / "parity_windows.npy").astype(np.float32)
    synth_audio = synth[:, CONTEXT:].reshape(-1)
    real = real_audio()
    sets = {"synth": synth_audio, "real": real}
    jit = load_jit()
    ref = {}
    for key, audio in sets.items():
        np.save(CACHE / f"{key}_windows.npy", windows(audio))
        ref[key] = jit_probs(jit, audio).numpy()
        rs = segments(ref[key])
        print(f"{key}: {len(audio) / SAMPLE_RATE:.1f} s, {len(ref[key])} windows, "
              f"ref {len(rs)} segments, {sum(e - s for s, e in rs) / len(audio):.1%} speech")

    summary = {}
    for v in args.variants:
        print(f"\n=== {v} ===")
        for u in args.units:
            out = CACHE / f"{v}_{u}.json"
            p = subprocess.run([sys.executable, __file__, "--calls", str(args.calls),
                                "--worker", v, u, str(out)], capture_output=True, text=True)
            if p.returncode != 0:
                print(f"  [{u}] FAILED: {(p.stderr.strip().splitlines() or ['?'])[-1][:200]}")
                continue
            r = json.loads(out.read_text())
            line = (f"  [{u:>3}] load {r['load_ms']:6.0f} ms | median {r['med_us']:5.0f} us "
                    f"p95 {r['p95_us']:5.0f} us")
            row = {k: r[k] for k in ("load_ms", "med_us", "p95_us")}
            for key in sets:
                pr = np.load(CACHE / f"{v}_{u}_{key}.npy")
                d = np.abs(pr - ref[key])
                agree = ((pr > 0.5) == (ref[key] > 0.5)).mean()
                sc = seg_compare(segments(ref[key]), segments(pr), len(pr) * WINDOW)
                line += (f"\n        {key:>5}: max|dp| {d.max():.2e} mean {d.mean():.1e} | "
                         f"win@0.5 {agree:.3%} | {sc} | rss {r[key + '_rss_per_call']:.0f} B/call")
                row[key] = {"max": float(d.max()), "mean": float(d.mean()), "agree": float(agree),
                            "segs": sc}
            summary[f"{v}/{u}"] = row
            print(line, flush=True)
    (OUT / "parity.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
