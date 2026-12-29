# Interface copy

For every user-facing string: the app, the SorokaKit catalogs, the landing, release notes.

Russian: address the user as «вы», imperative for actions, up to ~20 words per sentence, no «просто / очень / легко». No dash or
hyphen as punctuation (only in ranges «5–10»), «…» for waiting states, NBSP before units («200 мс»), «ёлочки», bold only for names
of interface elements. An error says what happened and what to do.
English: the same rules; sentence case for labels, toggles and headings, title case for buttons and menu items (“Check for
Updates…”); buttons are verbs; curly quotes for element names, bold for System Settings paths.

| Term | English | Meaning / not used |
|---|---|---|
| диктовка, клавиша диктовки | dictation, dictation key | |
| расшифровка | transcript | not «транскрипт» |
| модели, языки | models, languages | what gets downloaded; not «пакеты» |
| слова-паразиты | filler words | |
| конец фразы | end of phrase | Smart Turn |
| Словарь, Замены, Имена и термины | Vocabulary, Replacements, Names and terms | |
| Автопунктуация, Автопрописные | see the catalog | as in Apple's keyboard settings |
| Neural Engine | Neural Engine | not «нейронный движок» |
| технические метрики | technical metrics | not «телеметрия», «аналитика», «статистика» |
| папка «Программы» | Applications folder | |
| Системные настройки → Конфиденциальность и безопасность | System Settings → Privacy & Security | |
| Универсальный доступ, «Мониторинг ввода», «Микрофон» | Accessibility, Input Monitoring, Microphone | 27.3+: see above |
| «Запись экрана и системного звука» → «Только запись системного звука» | Screen & System Audio Recording → System Audio Recording Only | |
| Клавиатура → «Нажатие клавиши 🌐» → «действие не требуется» | Keyboard → Press 🌐 key to → Do Nothing | |

Localization details: Xcode adds new strings to the catalogs when it builds; from the command line, build and then run `xcrun
xcstringstool sync <catalog> --stringsdata <OBJROOT>/…/*.stringsdata`. Plurals are catalog variations, units and durations use
`FormatStyle`, never a hard-coded «мс» or a fixed locale. Pack titles come from `packs.json` (`titles` / `details`). The interface
language is independent of the dictation language. Show the app's name as `AppInfo.name` (Soroka or Soroka Dev).
