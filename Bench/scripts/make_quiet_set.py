#!/usr/bin/env python3
"""Attenuated copy of a manifest (quiet-speaker tests: VAD recall on −50…−60 dBFS speech).

usage: uv run --with numpy --with soundfile scripts/make_quiet_set.py manifests/fleurs_ru_test_100.jsonl --db -30
       → data/<name>_q30/*.wav, manifests/<name>_q30.jsonl
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("manifest")
ap.add_argument("--db", type=float, default=-30)
a = ap.parse_args()

src = Path(a.manifest)
name = f"{src.stem}_q{abs(int(a.db))}"
bench = Path(__file__).resolve().parent.parent
out_dir = bench / "data" / name
out_dir.mkdir(parents=True, exist_ok=True)
gain = 10 ** (a.db / 20)
lines = []
for line in open(src):
    item = json.loads(line)
    audio, sr = sf.read(str((src.parent / item["audio"]).resolve()), dtype="float32")
    path = out_dir / Path(item["audio"]).name
    sf.write(str(path), audio * gain, sr, subtype="FLOAT")
    item["id"] += f"_q{abs(int(a.db))}"
    item["audio"] = f"../data/{name}/{path.name}"
    lines.append(json.dumps(item, ensure_ascii=False))
(bench / "manifests" / f"{name}.jsonl").write_text("\n".join(lines) + "\n")
print(f"{len(lines)} items → manifests/{name}.jsonl")
