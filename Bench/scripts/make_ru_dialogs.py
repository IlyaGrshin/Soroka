"""Russian multi-speaker "dialogs" for live diarization: alternating turns of different Russian LibriSpeech (RuLS,
test split, speaker id in the file path) readers with natural gaps, plus a reference RTTM.

    uv run --with pyarrow --with soundfile --with numpy --with librosa scripts/make_ru_dialogs.py

Input:  data/diar/raw/ruls_test.parquet (https://huggingface.co/api/datasets/istupakov/russian_librispeech/parquet/default/test/0.parquet)
Output: data/diar/ru/<name>.wav (16 kHz mono) + <name>.rttm, manifests/diar_ru.jsonl
Sets (≈4 min each): mf_* (male + female), mm (two male readers of the closest median pitch), ff, 3spk.
Reference speech regions come from an energy VAD on each clean clip (pauses < 0.3 s bridged), like tts_2spk.
FLEURS has gender but no speaker id and Golos has neither, so RuLS is the only open Russian set here with speaker ids.
"""

import io
import json
import random
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/diar/raw/ruls_test.parquet"
OUT = ROOT / "data/diar/ru"
SR = 16_000


def load():
    t = pq.read_table(RAW).to_pylist()
    by = {}
    for row in t:
        spk = row["audio_filepath"].split("/")[1]
        x, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != SR:
            x = librosa.resample(x, orig_sr=sr, target_sr=SR)
        by.setdefault(spk, []).append(x)
    return by


def median_f0(clips):
    f0s = []
    for x in clips[:12]:
        f0, voiced, _ = librosa.pyin(x[: SR * 6], fmin=60, fmax=400, sr=SR, frame_length=1024)
        f0s.extend(f0[voiced & ~np.isnan(f0)])
    return float(np.median(f0s)) if f0s else 0.0


def speech_regions(x, frame=320, gap=0.3):
    """Energy VAD on a clean clip: frames above (peak − 35 dB), pauses < `gap` bridged → [(start, end)] seconds."""
    n = len(x) // frame
    e = np.array([10 * np.log10(np.mean(x[i * frame:(i + 1) * frame] ** 2) + 1e-12) for i in range(n)])
    on = e > e.max() - 35
    regions, start = [], None
    for i, v in enumerate(list(on) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            regions.append([start * frame / SR, i * frame / SR])
            start = None
    merged = []
    for r in regions:
        if merged and r[0] - merged[-1][1] < gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(s, e) for s, e in merged if e - s >= 0.1]


def trim(x):
    r = speech_regions(x)
    if not r:
        return x
    a, b = max(int(r[0][0] * SR) - 1600, 0), min(int(r[-1][1] * SR) + 1600, len(x))
    return x[a:b]


def make_dialog(name, speakers, clips, rng, minutes=4.0):
    """Turns alternate between speakers (random next speaker ≠ current for 3+), 1–3 utterances per turn, gaps
    mostly 0.15–0.5 s (quick replies), sometimes 0.5–1.2 s; per-speaker level offsets ±4 dB."""
    gain = {s: 10 ** (rng.uniform(-4, 4) / 20) for s in speakers}
    pools = {s: rng.sample(clips[s], len(clips[s])) for s in speakers}
    audio, rttm, t = [np.zeros(int(0.5 * SR), np.float32)], [], 0.5
    current = None
    while t < minutes * 60:
        current = rng.choice([s for s in speakers if s != current])
        for _ in range(rng.choice([1, 1, 2, 3])):
            if not pools[current]:
                pools[current] = rng.sample(clips[current], len(clips[current]))
            x = trim(pools[current].pop()) * gain[current]
            x = x / max(1.0, float(np.abs(x).max()) / 0.95)
            for s, e in speech_regions(x):
                rttm.append((t + s, t + e, current))
            audio.append(x)
            t += len(x) / SR
            inner = rng.uniform(0.2, 0.6)  # pause inside a turn
            audio.append(np.zeros(int(inner * SR), np.float32))
            t += inner
        gap = rng.uniform(0.0, 0.35) if rng.random() < 0.6 else rng.uniform(0.35, 1.0)
        audio.append(np.zeros(int(gap * SR), np.float32))
        t += gap
    y = np.concatenate(audio)
    # Faint noise floor so silence isn't digital zero (−65 dBFS).
    y = y + np.random.default_rng(len(name)).normal(0, 10 ** (-65 / 20), len(y)).astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    sf.write(OUT / f"{name}.wav", y, SR)
    with open(OUT / f"{name}.rttm", "w") as f:
        for s, e, spk in sorted(rttm):
            f.write(f"SPEAKER {name} 1 {s:.3f} {e - s:.3f} <NA> <NA> spk{spk} <NA> <NA>\n")
    return len(y) / SR


def main():
    rng = random.Random(7)
    clips = load()
    f0 = {s: median_f0(c) for s, c in clips.items()}
    print("median F0 per speaker:", {s: round(v) for s, v in sorted(f0.items(), key=lambda kv: kv[1])})
    male = sorted([s for s in f0 if f0[s] < 165], key=lambda s: f0[s])
    female = sorted([s for s in f0 if f0[s] >= 165], key=lambda s: f0[s])
    print("male:", male, "female:", female)
    sets = []
    for i, (m, w) in enumerate(zip(male, female)):
        sets.append((f"mf_{i + 1}", [m, w]))
    if len(male) >= 2:
        pair = min(((a, b) for a in male for b in male if a < b), key=lambda p: abs(f0[p[0]] - f0[p[1]]))
        sets.append(("mm", list(pair)))
    if len(female) >= 2:
        pair = min(((a, b) for a in female for b in female if a < b), key=lambda p: abs(f0[p[0]] - f0[p[1]]))
        sets.append(("ff", list(pair)))
    if len(male) + len(female) >= 3:
        sets.append(("3spk", (male[:2] + female[:1]) if len(male) >= 2 else (male[:1] + female[:2])))
    manifest = []
    for name, spk in sets:
        dur = make_dialog(f"ru_{name}", spk, clips, rng)
        print(f"ru_{name}: speakers {spk} (F0 {[round(f0[s]) for s in spk]}), {dur:.0f} s")
        manifest.append({"id": f"ru_{name}", "audio": f"../data/diar/ru/ru_{name}.wav",
                         "rttm": f"../data/diar/ru/ru_{name}.rttm", "speakers": spk,
                         "f0": [round(f0[s]) for s in spk]})
    with open(ROOT / "manifests/diar_ru.jsonl", "w") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
