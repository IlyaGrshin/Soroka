"""Real Russian YouTube conversations (podcasts/interviews, 2–3 speakers) for live diarization: 5-minute excerpts
of `leshinsky/ru-youtube-diarization` (Apache-2.0; Label Studio speaker segments, corrected by hand) → 16 kHz mono
wav + RTTM + manifests/diar_ytru.jsonl.

    zsh -c 'cd data/diar/ytru && for f in README.md astrology.json movie_podcast.json youtube-1.json youtube-2.json \
        project-35-at-2025-05-08-20-14-e3016d43.json clips/{astrology.wav,movie_podcast.wav,nr3hmL9bcPU.opus,\
        p0_iIC13bs8.opus,sFt2qKDPrj4.opus,yCX4MRy14zw.opus}; do curl -L --fail -sS -o ${f:t} \
        https://huggingface.co/datasets/leshinsky/ru-youtube-diarization/resolve/main/$f; done'
    python3 scripts/make_ytru_set.py          # needs ffmpeg

Excerpts start at 10 %, 45 % and 80 % of each recording (two for the short ones), so the labeller starts cold
mid-conversation, as when captions are switched on during a video.
"""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/diar/ytru"
OUT = SRC / "excerpts"
LENGTH = 300.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for jf in sorted(SRC.glob("*.json")):
        for task in json.loads(jf.read_text()):
            audio = SRC / Path(task["data"]["audio"]).name
            segs = []
            for ann in task["annotations"]:
                for r in ann["result"]:
                    v = r["value"]
                    if r["type"] == "labels" and v["end"] - v["start"] > 0.05:
                        segs.append((v["start"], v["end"], v["labels"][0].replace(" ", "")))
            total = task["annotations"][0]["result"][0]["original_length"]
            starts = [0.1, 0.45, 0.8] if total > 1500 else [0.1, 0.55]
            for i, frac in enumerate(starts):
                t0 = round(total * frac)
                name = f"yt_{audio.stem}_{i + 1}"
                wav = OUT / f"{name}.wav"
                if not wav.exists():
                    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t0), "-t", str(LENGTH), "-i", str(audio),
                                    "-ac", "1", "-ar", "16000", str(wav)], check=True)
                with open(OUT / f"{name}.rttm", "w") as f:
                    for s, e, lab in sorted(segs):
                        s, e = max(s - t0, 0.0), min(e - t0, LENGTH)
                        if e - s > 0.05:
                            f.write(f"SPEAKER {name} 1 {s:.3f} {e - s:.3f} <NA> <NA> {lab} <NA> <NA>\n")
                manifest.append({"id": name, "audio": f"../data/diar/ytru/excerpts/{name}.wav",
                                 "rttm": f"../data/diar/ytru/excerpts/{name}.rttm", "offset_s": t0})
    with open(ROOT / "manifests/diar_ytru.jsonl", "w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    print(f"{len(manifest)} excerpts")


if __name__ == "__main__":
    main()
