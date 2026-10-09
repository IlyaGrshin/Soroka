"""Dictation-like RU sets with known sentence boundaries for end-of-utterance evaluation.

    uv run --project coreml make_eval_sets.py --manifests <repo>/Bench/manifests

Audio → $SOROKA_BENCH_DATA/turn/*.wav (gitignored), manifests → <manifests>/turn_*.jsonl.
Each manifest line has `turn_gaps`: [[start, end, kind], ...] in samples, kind = "end" (sentence/utterance
boundary: a cut here is correct) or "mid" (pause inside a sentence: a cut here is a mid-phrase cut).

  turn_fleurs_ru   15 × 3 FLEURS-ru read sentences (refs with punctuation), 0.7 s gaps (−60 dBFS noise)
  turn_golos_ru    15 × 4 Golos crowd utterances (spoken requests), 0.7 s gaps
  turn_hesitant_ru 8 TTS dictations (`say -v Milena`) with 0.45–0.7 s hesitation pauses inside sentences
                   ("ну… вот…", "что… э-э…") and 1 s pauses between sentences
"""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from common import BENCH_DATA, SAMPLE_RATE

GAP = int(0.7 * SAMPLE_RATE)
RNG = np.random.default_rng(7)

# «|N» = hesitation pause of N ms inside a sentence, «||» = sentence boundary (1 s).
HESITANT = [
    "Ну, |600 вот, |500 я думаю, что нам надо |600 перенести встречу на четверг. || Напиши Пете, что я опоздаю.",
    "Давай так: |500 сначала мы проверим отчёт, |600 а потом |500 отправим его клиенту. || Спасибо.",
    "Мне кажется, |600 что эта идея, |500 ну, |500 не самая удачная. || Давай обсудим её завтра утром.",
    "Купи, пожалуйста, |600 молоко, |500 хлеб и |600 яйца. || И ещё кофе, если будет.",
    "Короче, |600 встреча переносится на |700 понедельник. || Всех предупреди, пожалуйста.",
    "Я хотел сказать, что |600 э-э |500 релиз будет в пятницу. || Если всё пройдёт хорошо.",
    "Значит, |500 по бюджету: |600 двести тысяч на рекламу и |600 сто на разработку. || Остальное потом.",
    "Ну вот, |600 собственно, |500 и всё, что я хотел |600 сказать. || Перезвоню вечером.",
]


def noise(n):
    return (RNG.standard_normal(n) * 0.001).astype(np.float32)


def speech_extent(audio):
    """First/last 10 ms frame above 15% of the clip's loud-frame RMS (5% catches breaths and noise tails)."""
    f = audio[: len(audio) // 160 * 160].reshape(-1, 160)
    rms = np.sqrt((f ** 2).mean(1))
    loud = np.flatnonzero(rms > 0.15 * np.percentile(rms, 95))
    return (int(loud[0]) * 160, int(loud[-1] + 1) * 160) if len(loud) else (0, len(audio))


def load_manifest(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def concat_set(name, source_manifest, per_item, items, min_s, max_s, manifests_dir):
    rows = [r for r in load_manifest(source_manifest) if r.get("ref_text")]
    picked = []
    for r in rows:
        audio, sr = sf.read((Path(source_manifest).parent / r["audio"]).resolve(), dtype="float32")
        assert sr == SAMPLE_RATE
        if min_s <= len(audio) / sr <= max_s:
            picked.append((r, audio))
        if len(picked) == per_item * items:
            break
    out_dir = BENCH_DATA / "turn"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(items):
        group = picked[i * per_item:(i + 1) * per_item]
        audio = [noise(int(0.3 * SAMPLE_RATE))]
        pos = len(audio[0])
        gaps = []
        for j, (r, a) in enumerate(group):
            s, e = speech_extent(a)
            if j > 0:
                gaps[-1][1] = pos + s  # gap ends where the next utterance's speech starts
            audio.append(a)
            pos += len(a)
            gaps.append([pos - len(a) + e, None, "end"])
            audio.append(noise(GAP if j < per_item - 1 else SAMPLE_RATE))
            pos += len(audio[-1])
        gaps[-1][1] = pos
        wav = out_dir / f"{name}_{i:02d}.wav"
        sf.write(wav, np.concatenate(audio), SAMPLE_RATE, subtype="PCM_16")
        refs = [r["ref_text"] for r, _ in group]
        puncts = [r.get("ref_punct_text") or r["ref_text"] for r, _ in group]
        lines.append({"id": f"{name}_{i:02d}", "audio": f"../data/turn/{wav.name}", "lang": "ru", "domain": name,
                      "ref_text": " ".join(refs), "ref_punct_text": " ".join(puncts), "ref_parts": refs,
                      "turn_gaps": [g for g in gaps[:-1]]})
    (manifests_dir / f"{name}.jsonl").write_text("\n".join(json.dumps(l, ensure_ascii=False) for l in lines) + "\n")
    print(f"{name}: {len(lines)} items")


def pause_runs(audio, min_len):
    f = audio[: len(audio) // 160 * 160].reshape(-1, 160)
    quiet = list(np.sqrt((f ** 2).mean(1)) < 1e-3) + [False]
    runs, start = [], None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        if not q and start is not None:
            if i - start >= min_len * 100:
                runs.append([start * 160, i * 160])
            start = None
    return runs


def hesitant_set(manifests_dir):
    out_dir = BENCH_DATA / "turn"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, text in enumerate(HESITANT):
        kinds = ["end" if m == "||" else "mid" for m in re.findall(r"\|\||\|\d+", text)]
        spoken = re.sub(r"\|(\d+)", r"[[slnc \1]]", text.replace("||", "[[slnc 1000]]"))
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "x.wav"
            subprocess.run(["say", "-v", "Milena", "-o", str(raw), "--data-format=LEI16@16000", spoken], check=True)
            audio, sr = sf.read(raw, dtype="float32")
        audio = np.concatenate([noise(int(0.3 * SAMPLE_RATE)), audio, noise(SAMPLE_RATE)])
        audio = audio + noise(len(audio)) * 0.3  # keep a noise floor in the synthetic silences
        runs = [r for r in pause_runs(audio, 0.35) if r[0] > int(0.35 * SAMPLE_RATE) and r[1] < len(audio) - SAMPLE_RATE // 2]
        if len(runs) != len(kinds):
            print(f"hesitant {i}: {len(runs)} pauses found, {len(kinds)} expected; skipped ({runs})")
            continue
        wav = out_dir / f"turn_hesitant_ru_{i:02d}.wav"
        sf.write(wav, audio, SAMPLE_RATE, subtype="PCM_16")
        clean = re.sub(r"\s*\|\|?\d*\s*", " ", text).strip()
        lines.append({"id": f"turn_hesitant_ru_{i:02d}", "audio": f"../data/turn/{wav.name}", "lang": "ru",
                      "domain": "turn_hesitant", "ref_text": clean, "ref_punct_text": clean,
                      "turn_gaps": [[a, b, k] for (a, b), k in zip(runs, kinds)]})
    (manifests_dir / "turn_hesitant_ru.jsonl").write_text(
        "\n".join(json.dumps(l, ensure_ascii=False) for l in lines) + "\n")
    print(f"turn_hesitant_ru: {len(lines)} items")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True, type=Path)
    args = ap.parse_args()
    src = BENCH_DATA.parent / "manifests"
    concat_set("turn_fleurs_ru", src / "fleurs_ru_test.jsonl", 3, 15, 5, 12, args.manifests)
    concat_set("turn_golos_ru", src / "golos_crowd_test_1k.jsonl", 4, 15, 2, 6, args.manifests)
    hesitant_set(args.manifests)


if __name__ == "__main__":
    main()
