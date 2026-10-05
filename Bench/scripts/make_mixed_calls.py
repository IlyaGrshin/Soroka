#!/usr/bin/env python3
"""Simulated two-channel calls with Russian and English speakers (language ID + post-call pass benchmark).

Speakers with many utterances: Russian LibriSpeech (RuLS test, speaker id in the path) and LibriSpeech test-clean.
Each call is a timeline of turns (1–2 utterances each, 0.3–1.0 s gaps); a turn plays on the app channel ("Собеседники",
two remote speakers) or on the mic channel ("Я"), the other channel stays silent (−75 dBFS noise).
Kinds: mixed (remote RU + remote EN, mic RU), mixed_en_me (remote RU + EN, mic EN), ru (all RU), en (all EN).

usage: uv run --with pyarrow --with soundfile --with numpy scripts/make_mixed_calls.py [--ruls <ruls_test.parquet>]
→ Bench/data/calls_mix/<call>_{app,mic}.wav + <call>.json (reference turns) + Bench/manifests/calls_mix.jsonl
"""
import argparse
import glob
import io
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "calls_mix"
SR = 16_000


def load_ruls(path: str) -> dict[str, list[tuple[bytes, str]]]:
    t = pq.read_table(path, columns=["audio", "duration", "text", "audio_filepath"])
    by = defaultdict(list)
    for a, d, text, fp in zip(t.column("audio").to_pylist(), t.column("duration").to_pylist(),
                              t.column("text").to_pylist(), t.column("audio_filepath").to_pylist()):
        if 2.0 <= d <= 12.0:
            by["ru" + fp.split("/")[1]].append((a["bytes"], text))
    return by


def load_libri(raw: str) -> dict[str, list[tuple[bytes, str]]]:
    by = defaultdict(list)
    for f in sorted(glob.glob(raw + "/*.parquet")):
        t = pq.read_table(f, columns=["audio", "text", "speaker_id"])
        for a, text, spk in zip(t.column("audio").to_pylist(), t.column("text").to_pylist(), t.column("speaker_id").to_pylist()):
            by[f"en{spk}"].append((a["bytes"], text.lower()))
    return by


def decode(b: bytes) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(b), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == SR, sr
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruls", default=str(ROOT / "data" / "diar" / "raw" / "ruls_test.parquet"))
    ap.add_argument("--libri", default=str(ROOT / "data" / "raw" / "librispeech_clean_test_500"))
    ap.add_argument("--turns", type=int, default=24)
    args = ap.parse_args()
    rng = random.Random(11)
    ru, en = load_ruls(args.ruls), load_libri(args.libri)
    ru_spk = sorted([s for s, u in ru.items() if len(u) >= 30], key=lambda s: -len(ru[s]))
    en_spk = sorted([s for s, u in en.items() if len(u) >= 30], key=lambda s: -len(en[s]))
    print(f"RU speakers {len(ru_spk)}, EN speakers {len(en_spk)}")
    pools = {**ru, **en}
    used = defaultdict(int)
    OUT.mkdir(parents=True, exist_ok=True)
    kinds = [("mixed", ["ru", "en"], "ru"), ("mixed_en_me", ["ru", "en"], "en"), ("ru", ["ru", "ru"], "ru"),
             ("en", ["en", "en"], "en")]
    lines = []
    ri, ei = itertools.cycle(ru_spk), itertools.cycle(en_spk)
    for rep in range(2):
        for kind, remote_langs, mic_lang in kinds:
            pick = lambda lang: next(ri) if lang == "ru" else next(ei)
            remote = [pick(l) for l in remote_langs]
            me = pick(mic_lang)
            call = f"{kind}_{rep}"
            app, mic, turns, t = [], [], [], 0.0
            for n in range(args.turns):
                who = me if n % 4 == 3 else remote[rng.random() < 0.5]
                lang = who[:2]
                parts = []
                for _ in range(1 if rng.random() < 0.6 else 2):
                    b, text = pools[who][used[who] % len(pools[who])]
                    used[who] += 1
                    parts.append((decode(b), text))
                audio = np.concatenate([p[0] for p in parts])
                gap = rng.uniform(0.3, 1.0)
                silence = np.zeros(int(gap * SR), dtype=np.float32)
                start = t + gap
                (mic if who == me else app).append(np.concatenate([silence, audio]))
                (app if who == me else mic).append(np.zeros(len(silence) + len(audio), dtype=np.float32))
                t = start + len(audio) / SR
                turns.append({"channel": "mic" if who == me else "app", "speaker": who, "lang": lang,
                              "start": round(start, 3), "end": round(t, 3), "text": " ".join(p[1] for p in parts)})
            noise = lambda n: (rng.random() * 0 + np.random.default_rng(rep).uniform(-1, 1, n) * 10 ** (-75 / 20) * 3 ** 0.5).astype(np.float32)
            for name, chunks in (("app", app), ("mic", mic)):
                x = np.concatenate(chunks + [np.zeros(SR, dtype=np.float32)])
                sf.write(OUT / f"{call}_{name}.wav", x + noise(len(x)), SR, subtype="PCM_16")
            (OUT / f"{call}.json").write_text(json.dumps({"id": call, "kind": kind, "turns": turns}, ensure_ascii=False, indent=1))
            lines.append(json.dumps({"id": call, "kind": kind, "app": f"../data/calls_mix/{call}_app.wav",
                                     "mic": f"../data/calls_mix/{call}_mic.wav", "ref": f"../data/calls_mix/{call}.json"}))
            print(f"{call}: {t / 60:.1f} min, remote {remote}, me {me}")
    (ROOT / "manifests" / "calls_mix.jsonl").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
