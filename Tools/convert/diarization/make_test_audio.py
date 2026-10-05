"""Build diarization test audio + reference RTTMs.

    uv run make_test_audio.py [--ami]

1. Synthetic conversations from macOS TTS voices (`say` -> afconvert 16 kHz mono int16),
   concatenated with pauses and a few deliberate overlaps. The reference RTTM is derived
   from the known placement of each utterance, tightened to its voiced part (energy VAD on
   the clean single-speaker clip, internal pauses < 0.3 s bridged, like a human annotator).
2. (--ami) AMI meeting ES2004a (Mix-Headset, CC-BY-4.0) + the pyannote AMI-diarization-setup
   "only_words" reference RTTM.

Writes .cache/audio/<name>.wav and out/testdata/<name>.rttm (+ .json with turn list).
"""

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
AUDIO = ROOT / ".cache" / "audio"
TTS = ROOT / ".cache" / "tts"
REF = ROOT / "out" / "testdata"
SR = 16000

VOICES = {"milena": "Milena", "samantha": "Samantha", "daniel": "Daniel", "karen": "Karen"}

# (speaker, text, offset): offset = start relative to end of previous utterance (s);
# negative offset => overlap with the previous utterance.
CONV_4SPK = [
    ("samantha", "Good morning everyone, thanks for joining. Let's start with the project status.", 0.6),
    ("daniel", "Sure. The backend migration is done, and we moved all services last Thursday.", 0.5),
    ("milena", "Отлично. А что с мобильным приложением? Мы успеваем к релизу?", 0.7),
    ("samantha", "Milena, could you repeat that in English for Karen?", 0.4),
    ("milena", "Of course. I asked whether the mobile app is on track for the release.", 0.5),
    ("karen", "Mostly yes. We still have two crashes on older iPhones that we are investigating.", 0.6),
    ("daniel", "I can help with that, I fixed something similar last year.", -0.8),
    ("karen", "That would be great, thank you Daniel.", 0.3),
    ("samantha", "Okay. Next topic is the budget. We are about ten percent over plan this quarter.", 0.9),
    ("milena", "Это из-за облачных расходов. Я подготовлю отчёт к пятнице.", 0.6),
    ("daniel", "Mostly storage costs, I think. We keep too many old snapshots.", -0.5),
    ("karen", "We could set a retention policy of thirty days.", 0.4),
    ("samantha", "Good idea. Daniel, please draft the policy, and Karen will review it.", 0.5),
    ("daniel", "Will do.", 0.3),
    ("milena", "И ещё одно: давайте перенесём демо на следующую среду.", 0.8),
    ("samantha", "Wednesday works for me. Any objections?", 0.5),
    ("karen", "No objections.", 0.3),
    ("daniel", "Fine by me.", -0.3),
    ("samantha", "Great, thanks everyone. See you on Wednesday.", 0.6),
]

CONV_2SPK = [
    ("milena", "Привет! Ты уже посмотрел мой отчёт по продажам?", 0.5),
    ("daniel", "Hi Milena. Yes, I read it this morning. The numbers look good.", 0.5),
    ("milena", "Спасибо. Меня немного беспокоит третий квартал, там спад.", 0.6),
    ("daniel", "That's expected, it is the summer season. We saw the same last year.", 0.4),
    ("milena", "Хорошо, тогда я добавлю сравнение с прошлым годом.", 0.5),
    ("daniel", "Good idea. Also add a chart by region, please.", -0.4),
    ("milena", "Договорились. Пришлю новую версию завтра.", 0.5),
    ("daniel", "Perfect. Talk to you tomorrow.", 0.4),
]


def tts(voice: str, text: str, key: str) -> np.ndarray:
    TTS.mkdir(parents=True, exist_ok=True)
    aiff, wav = TTS / f"{key}.aiff", TTS / f"{key}.wav"
    if not wav.exists():
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
                        str(aiff), str(wav)], check=True)
        aiff.unlink()
    audio, sr = sf.read(wav, dtype="float32")
    assert sr == SR
    return audio


def voiced_regions(x: np.ndarray, bridge: float = 0.3) -> list[tuple[float, float]]:
    """Energy VAD on a clean TTS clip: 10 ms frames, threshold 35 dB below peak."""
    hop = SR // 100
    n = len(x) // hop
    e = 10 * np.log10(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    act = e > e.max() - 35.0
    regions, start = [], None
    for i, a in enumerate(act):
        if a and start is None:
            start = i
        if not a and start is not None:
            regions.append([start, i])
            start = None
    if start is not None:
        regions.append([start, n])
    merged = []
    for r in regions:
        if merged and (r[0] - merged[-1][1]) * 0.01 < bridge:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a * 0.01, b * 0.01) for a, b in merged if (b - a) * 0.01 >= 0.05]


def build(name: str, script) -> None:
    clips, turns = [], []
    cursor = 0.5  # leading silence
    prev_end = cursor
    for i, (spk, text, offset) in enumerate(script):
        audio = tts(VOICES[spk], text, f"{name}_{i:02d}_{spk}")
        regions = voiced_regions(audio)
        lead = regions[0][0]
        # place so that the *voiced* start is `offset` after the previous voiced end
        start = prev_end + offset - lead
        clips.append((start, audio))
        for a, b in regions:
            turns.append((start + a, start + b, spk))
        prev_end = max(prev_end, start + regions[-1][1])
    total = max(s + len(a) / SR for s, a in clips) + 1.0
    mix = np.zeros(int(total * SR) + 1, dtype=np.float32)
    for s, a in clips:
        i = int(round(s * SR))
        mix[i: i + len(a)] += a
    mix /= max(1.0, np.abs(mix).max() / 0.95)
    AUDIO.mkdir(parents=True, exist_ok=True)
    REF.mkdir(parents=True, exist_ok=True)
    sf.write(AUDIO / f"{name}.wav", mix, SR, subtype="PCM_16")
    with open(REF / f"{name}.rttm", "w") as f:
        for a, b, spk in sorted(turns):
            f.write(f"SPEAKER {name} 1 {a:.3f} {b - a:.3f} <NA> <NA> {spk} <NA> <NA>\n")
    (REF / f"{name}.json").write_text(json.dumps({
        "uri": name, "duration": round(total, 3), "speakers": sorted({t[2] for t in turns}),
        "script": [{"speaker": s, "text": t, "offset": o} for s, t, o in script],
    }, indent=1, ensure_ascii=False))
    print(f"{name}: {total:.1f}s, {len(turns)} reference segments")


AMI_URI = "ES2004a"
AMI_WAV = (f"https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{AMI_URI}/audio/"
           f"{AMI_URI}.Mix-Headset.wav")
AMI_RTTM = ("https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main/only_words/"
            f"rttms/test/{AMI_URI}.rttm")


def fetch_ami() -> None:
    AUDIO.mkdir(parents=True, exist_ok=True)
    REF.mkdir(parents=True, exist_ok=True)
    raw = AUDIO / f"{AMI_URI}.Mix-Headset.wav"
    if not raw.exists():
        urllib.request.urlretrieve(AMI_WAV, raw)
    x, sr = sf.read(raw, dtype="float32", always_2d=True)
    assert sr == SR, sr
    sf.write(AUDIO / "ami_es2004a.wav", x.mean(1), SR, subtype="PCM_16")
    rttm = urllib.request.urlopen(AMI_RTTM).read().decode()
    rttm = "\n".join(" ".join(["SPEAKER", "ami_es2004a"] + l.split()[2:])
                     for l in rttm.strip().splitlines()) + "\n"
    (REF / "ami_es2004a.rttm").write_text(rttm)
    print(f"ami_es2004a: {len(x) / SR:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ami", action="store_true")
    args = ap.parse_args()
    build("tts_4spk", CONV_4SPK)
    build("tts_2spk", CONV_2SPK)
    if args.ami:
        fetch_ami()


if __name__ == "__main__":
    main()
