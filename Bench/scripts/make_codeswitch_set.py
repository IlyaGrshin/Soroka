#!/usr/bin/env python3
"""Russian sentences with English terms (code-switching) via macOS TTS (Milena) — language ID must say "ru".

usage: python3 scripts/make_codeswitch_set.py → Bench/data/tts_cs/*.wav + Bench/manifests/tts_codeswitch_ru.jsonl
The English term is placed at the start of about a third of the sentences (the hardest case for a 1 s decision).
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "tts_cs"

SENTENCES = [
    "Давай сделаем code review завтра утром.",
    "Pull request уже висит третий день без апрува.",
    "Я задеплоил новую версию на staging.",
    "Feature flag выключен, поэтому пользователи ничего не видят.",
    "Нужно обновить dependencies и прогнать unit tests.",
    "Backend отвечает слишком медленно, latency под секунду.",
    "Мы обсудили roadmap на следующий квартал.",
    "Deadline по релизу сдвинули на пятницу.",
    "Скинь, пожалуйста, ссылку на Google Doc с требованиями.",
    "У нас daily standup в десять тридцать.",
    "Product manager попросил добавить onboarding.",
    "Machine learning модель переобучилась на старых данных.",
    "Я открыл issue в GitHub и приложил логи.",
    "Sprint planning перенесли на вторник.",
    "Кэш в Redis надо чистить после каждого деплоя.",
    "Этот endpoint возвращает четыреста четыре.",
    "Design review прошёл нормально, замечаний немного.",
    "Я посмотрел dashboard в Grafana, там всё зелёное.",
    "Call с клиентом будет в три часа.",
    "Мы используем Kubernetes и Docker для всех сервисов.",
    "Performance упал после последнего merge.",
    "Надо написать integration tests для платёжного модуля.",
    "Customer success жалуется на долгий ответ саппорта.",
    "Release notes я допишу сегодня вечером.",
    "У меня есть пара вопросов по API documentation.",
    "Frontend команда уже закончила новый layout.",
    "Давай зашарим экран и пройдёмся по слайдам.",
    "Budget на маркетинг пока не утвердили.",
    "Я поставил reminder в календаре на понедельник.",
    "Load balancer иногда отдаёт пятисотые ошибки.",
    "Нам нужен fallback, если сервис недоступен.",
    "Слушай, а ты видел новый iPhone?",
    "Open source лицензия позволяет коммерческое использование.",
    "Мы сделали A B тест, конверсия выросла на два процента.",
    "Stakeholders хотят увидеть прототип до конца месяца.",
    "Я забыл закоммитить изменения в main branch.",
    "Weekly sync сегодня отменяется, все в отпуске.",
    "Этот баг воспроизводится только в Safari.",
    "Отправь мне, пожалуйста, invoice на почту.",
    "Data pipeline падает каждую ночь в два часа.",
]


def synth(voice: str, text: str, out: Path) -> None:
    aiff = out.with_suffix(".aiff")
    subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(out)], check=True)
    aiff.unlink()


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, text in enumerate(SENTENCES):
        wav = DATA / f"cs_{i:02d}.wav"
        if not wav.exists():
            synth("Milena", text, wav)
        lines.append(json.dumps({"id": f"tts_cs_{i:02d}", "audio": f"../data/tts_cs/{wav.name}", "lang": "ru",
                                 "domain": "tts_codeswitch", "ref_text": text, "ref_punct_text": text}, ensure_ascii=False))
    (ROOT / "manifests" / "tts_codeswitch_ru.jsonl").write_text("\n".join(lines) + "\n")
    print(f"{len(SENTENCES)} files → {DATA}")


if __name__ == "__main__":
    main()
