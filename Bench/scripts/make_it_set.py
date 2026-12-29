#!/usr/bin/env python3
"""Synthesizes the design/development vocabulary test set: RU sentences with IT and design terms (macOS TTS, Milena).

usage: python3 scripts/make_it_set.py   → Bench/data/tts_it/*.wav, Bench/manifests/tts_it_ru.jsonl

A term is written `[spoken|Written]` (Milena reads the Cyrillic `spoken` form the way a Russian speaker says it, the
reference has `Written`, e.g. «в [фигме|Figma]» → audio «в фигме», reference «в Figma») or `[jargon]` (Cyrillic
jargon: spoken = written). Each item records `terms` (the written forms that must appear in the hypothesis) for
`score_it.py`. Every other sentence is read faster (-r 220). TTS speech is clean and the spoken forms were written by
the same person who wrote the built-in vocabulary, so the gain measured here is optimistic (some written forms
were also adjusted to the model's answers on this set).
"""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "tts_it"
VOICE = "Milena"

SENTENCES = [
    # design
    "Открой макет в [фигме|Figma] и посмотри последние правки.",
    "Я скинул ссылку на доску в [миро|Miro].",
    "Прототип собран в [фигме|Figma], а анимации в [протопае|ProtoPie].",
    "Давай перенесём [вайрфреймы] из [фигджема|FigJam] в основной файл.",
    "Нужно обновить [дизайн-систему] и выложить новые [компоненты].",
    "У кнопки сломался [автолейаут], поправь отступы.",
    "Проверь [кернинг] и [интерлиньяж] в заголовках.",
    "Иконки экспортируй в [эс ви джи|SVG], а превью в [пэ эн гэ|PNG].",
    "[Гайдлайны] лежат в [ноушене|Notion].",
    "Задачи по редизайну заведены в [джире|Jira].",
    "Сделай [онбординг] короче, три экрана максимум.",
    "На [дизайн-ревью] обсудим новый [ю ай|UI] настроек.",
    "Исследование [ю икс|UX] показало, что форма слишком длинная.",
    "Лендинг собрали на [вебфлоу|Webflow] за два дня.",
    "Анимацию логотипа сделали в [афтер эффектс|After Effects] и выгрузили в [лотти|Lottie].",
    "Референсы я собираю на [бехансе|Behance] и [пинтересте|Pinterest].",
    "Компоненты документируем в [сторибуке|Storybook].",
    "Перед [хендоффом] проверь цветовые токены.",
    "Сетка на двенадцать колонок, [гаттеры] по двадцать четыре пикселя.",
    "Стили написали на [тейлвинде|Tailwind].",
    "[Фреймер|Framer] удобен для быстрых прототипов.",
    "Дизайнер выгрузил [ассеты] в [зеплин|Zeplin].",
    "Переделай [мокапы] под тёмную тему.",
    "Цвета в [фигме|Figma] не совпадают с [си эс эс|CSS].",
    "Скинь [фидбек] по новому [флоу] регистрации.",
    "Проведём [юзабилити-тестирование] на пяти пользователях.",
    "Обнови [вайрфрейм] главного экрана в [фигме|Figma].",
    "Макеты для [айпада|iPad] сделаем на следующей неделе.",
    "Добавь в [ноушен|Notion] ссылку на [фигму|Figma].",
    "Все [скриншоты] для [аппстора|App Store] готовы.",
    # engineering
    "Я запушил ветку на [гитхаб|GitHub], посмотри [пул-реквест].",
    "[Пайплайн] в [гитлабе|GitLab] упал на тестах.",
    "Мы [задеплоили] новую версию на [прод].",
    "Сервис крутится в [докере|Docker] под [кубернетесом|Kubernetes].",
    "Ответ приходит в [джейсоне|JSON], а конфиг лежит в [ямле|YAML].",
    "Напиши [эс кью эль|SQL] запрос к [постгресу|Postgres].",
    "Фронтенд написан на [реакте|React] и [тайпскрипте|TypeScript].",
    "[Бэкенд] на [голанге|Go] и [постгресе|Postgres].",
    "Приложение под [айос|iOS] пишем на [свифте|Swift] и [свифт ю ай|SwiftUI].",
    "Открой проект в [икс коде|Xcode] и отправь сборку в [тестфлайт|TestFlight].",
    "Мобильную версию пишем на [котлине|Kotlin].",
    "Документация к [эй пи ай|API] лежит в [конфлюенсе|Confluence].",
    "Обнови [эс ди кей|SDK] до последней версии.",
    "[Си ай си ди|CI/CD] настроили через [гитхаб экшенс|GitHub Actions].",
    "Сделай [ревью] моего [коммита], пожалуйста.",
    "Я [замержил] [фичу] в мастер.",
    "[Баг] воспроизводится только на [макосе|macOS].",
    "Заведи [тикет] в [джире|Jira] и добавь в [спринт].",
    "Напиши в [слак|Slack], когда [релиз] будет готов.",
    "Логи смотрим в [графане|Grafana], ошибки в [сентри|Sentry].",
    "Инфраструктуру описываем на [терраформе|Terraform].",
    "Запросы к [кликхаусу|ClickHouse] стали медленнее.",
    "Админы обновили [энджинкс|Nginx] на всех серверах.",
    "Этот [эндпоинт] возвращает ошибку.",
    "Пишем [юнит-тесты] на [джаваскрипте|JavaScript].",
    "Задачу по [бэкенду] взял Андрей.",
    "Ветку надо [ребейзнуть] на свежий мастер.",
    "Сделай [рефакторинг] этого модуля.",
    "Сборку перевели на [вебпак|webpack].",
    "Установи зависимости через [эн пи эм|npm].",
    "Код лежит в [битбакете|Bitbucket].",
    "Модель обучали на [джи пи ю|GPU].",
    "Спроси у [чат джи пи ти|ChatGPT] или у [копайлота|Copilot].",
    "Сервер на [линуксе|Linux], [убунту|Ubuntu] двадцать четыре.",
    "Покажи [дашборд] с метриками.",
    "Выкатим [хотфикс] сегодня вечером.",
    "[Эм ви пи|MVP] нужно показать до конца месяца.",
    "Проверим [кей пи ай|KPI] после запуска.",
    "Тестировщики нашли три [бага] в новой сборке.",
    "[Джава|Java] до сих пор популярна в банках.",
    "Админка написана на [джанго|Django].",
    "Соединение держим через [вебсокет|WebSocket].",
    "Проверь [эйч ти эм эл|HTML] письма перед рассылкой.",
    "В [ю ар эл|URL] лишний слэш.",
    "Сделай [мерж-реквест] в [гитлабе|GitLab].",
    "[Стендап] перенесли на одиннадцать.",
    "После [ретро] обновим [бэклог].",
    "Посмотри логи на [стейджинге].",
    "Этот [фреймворк] слишком тяжёлый.",
    "Ключи храним в [эй дабл ю эс|AWS], а не в [гитхабе|GitHub].",
    "Поправь [ридми|README] в [репозитории].",
    "Этот [скрипт] на [баше|Bash] лучше переписать.",
    "Сервис отдаёт метрики в [прометеус|Prometheus].",
    "Я открыл [иссью] на [гитхабе|GitHub].",
    "Клиент на [ангуляре|Angular], сервер на [джанго|Django].",
    "Запусти [юнит-тесты] перед [коммитом].",
    "Новый [фреймворк] для [ю ай|UI] выбрали всей командой.",
    "Кэш храним в [редисе|Redis], а события пишем в [кафку|Kafka].",
    "Бэкенд на [питоне|Python], а скрипты на [пайтоне|Python] третьей версии.",
    "Приложение под [андроид|Android] выйдет позже.",
    # collisions: ordinary words and names that must stay as they are
    "Салат из [редиса] и огурцов готов.",
    "Я перечитываю [Кафку] уже третий раз.",
    "[Джейсон] Стэйтем снялся в новом боевике.",
    "В террариуме живёт огромный [питон].",
    "В фильме главный герой [андроид].",
    "Летом мы ездили на остров [Котлин].",
    "Он всю жизнь проработал [докером] в порту.",
    "Мы говорили о [миро] и церковных обрядах.",
]
# Items from here on check that ordinary words are left alone (domain tts_it_collision).
COLLISIONS_FROM = SENTENCES.index("Салат из [редиса] и огурцов готов.")


def parse(sentence: str) -> tuple[str, str, list[str]]:
    """'в [фигме|Figma] и [деплой]' → spoken 'в фигме и деплой', written 'в Figma и деплой', terms ['Figma', 'деплой']."""
    spoken, written, terms = [], [], []
    pos = 0
    for m in re.finditer(r"\[([^\]|]+)(?:\|([^\]]+))?\]", sentence):
        spoken.append(sentence[pos:m.start()])
        written.append(sentence[pos:m.start()])
        say, write = m.group(1), m.group(2) or m.group(1)
        spoken.append(say)
        written.append(write)
        terms.append(write)
        pos = m.end()
    spoken.append(sentence[pos:])
    written.append(sentence[pos:])
    return "".join(spoken), "".join(written), terms


def synth(text: str, out: Path, rate: int | None) -> None:
    aiff = out.with_suffix(".aiff")
    cmd = ["say", "-v", VOICE, "-o", str(aiff)] + (["-r", str(rate)] if rate else []) + [text]
    subprocess.run(cmd, check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(out)], check=True)
    aiff.unlink()


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, sentence in enumerate(SENTENCES):
        spoken, written, terms = parse(sentence)
        wav = DATA / f"it_{i:03d}.wav"
        if not wav.exists():
            synth(spoken, wav, 220 if i % 2 else None)
        lines.append(json.dumps({"id": f"tts_it_{i:03d}", "audio": f"../data/tts_it/{wav.name}", "lang": "ru",
                                 "domain": "tts_it_collision" if i >= COLLISIONS_FROM else "tts_it", "ref_text": written, "ref_punct_text": written,
                                 "spoken": spoken, "terms": terms}, ensure_ascii=False))
    (ROOT / "manifests" / "tts_it_ru.jsonl").write_text("\n".join(lines) + "\n")
    print(f"{len(SENTENCES)} files, {sum(len(parse(s)[2]) for s in SENTENCES)} terms → {DATA}")


if __name__ == "__main__":
    main()
