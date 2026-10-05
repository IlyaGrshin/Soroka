"""Fixtures for the Swift parity test (`SmartTurnTests`, enabled by SOROKA_SMART_TURN_DIR=<out dir>):
out/fixtures/<clip>.audio.f32 (raw 16 kHz audio), <clip>.features.f32 (reference WhisperFeatureExtractor
[80, 800]) and fixtures.json {clip: P_fp32 from ONNX}. Run after reference.py.
"""

import json

import numpy as np

from common import OUT, test_clips

CLIPS = ["ru_01", "ru_01_cut60", "ru_05", "ru_08_cut60", "en_00", "paused_ru_0", "paused_ru_2_cut60", "silence", "noise"]


def main():
    ref = np.load(OUT / "reference.npz")
    clips = test_clips()
    d = OUT / "fixtures"
    d.mkdir(parents=True, exist_ok=True)
    probs = {}
    for name in CLIPS:
        clips[name].astype("<f4").tofile(d / f"{name}.audio.f32")
        ref[f"{name}/features"].astype("<f4").tofile(d / f"{name}.features.f32")
        probs[name] = float(ref[f"{name}/p_fp32"])
    (d / "fixtures.json").write_text(json.dumps(probs, indent=1) + "\n")
    print(probs)


if __name__ == "__main__":
    main()
