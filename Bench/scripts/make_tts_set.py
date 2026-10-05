#!/usr/bin/env python3
"""Synthesizes a small smoke-test set with macOS TTS (clean speech; for plumbing and latency, not accuracy claims).

usage: uv run scripts/make_tts_set.py   → Bench/data/tts/*.wav + Bench/manifests/tts_smoke_{ru,en}.jsonl
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "tts"

SETS = {
    "ru": ("Milena", [
        "Привет, как у тебя дела?",
        "Давай созвонимся завтра в десять утра и обсудим план релиза.",
        "Мне нужно отправить отчёт до пятницы, но данных пока не хватает.",
        "Купи, пожалуйста, молоко, хлеб и два килограмма яблок.",
        "Встреча переносится на вторник, пятнадцатое октября.",
        "Сегодня мы выпустили новую версию приложения для macOS.",
        "Почему тесты падают только на сервере сборки?",
        "Я думаю, что это решение слишком сложное для первой версии.",
        "Пожалуйста, проверь ссылку и напиши мне, если что-то не работает.",
        "Итого: три задачи готовы, две в работе, одна заблокирована.",
        "Добавь в план пункт про метрики задержки и энергопотребления.",
        "Мы обсуждали бюджет, сроки и риски проекта почти два часа, и в итоге решили сократить объём первой версии.",
    ]),
    "en": ("Samantha", [
        "Hi, how are you doing today?",
        "Let's schedule a call tomorrow at ten to discuss the release plan.",
        "The build is failing only on the continuous integration server.",
        "Please send me the report by Friday afternoon.",
        "We shipped the new version of the macOS app this morning.",
        "I think this approach is too complex for the first milestone.",
    ]),
}


def synth(voice: str, text: str, out: Path) -> None:
    aiff = out.with_suffix(".aiff")
    subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(out)], check=True)
    aiff.unlink()


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for lang, (voice, sentences) in SETS.items():
        lines = []
        for i, text in enumerate(sentences):
            wav = DATA / f"{lang}_{i:02d}.wav"
            if not wav.exists():
                synth(voice, text, wav)
            lines.append(json.dumps({"id": f"tts_{lang}_{i:02d}", "audio": f"../data/tts/{wav.name}", "lang": lang,
                                     "domain": "tts", "ref_text": text, "ref_punct_text": text}, ensure_ascii=False))
        (ROOT / "manifests" / f"tts_smoke_{lang}.jsonl").write_text("\n".join(lines) + "\n")
        print(f"{lang}: {len(sentences)} files")


if __name__ == "__main__":
    main()
