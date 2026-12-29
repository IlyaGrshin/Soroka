# Вставка через метод ввода: прототип (2026-12-15)

> **Warning: unsafe by design, experiment only.** This shelved prototype talks to Soroka over distributed notifications
> without any authentication. While it is the selected input method, any process of the same user can insert text into
> the focused field and read up to 64 characters before the caret. It is not part of the app, is not built with it and
> was never shipped. Do not install it on a Mac you use; if you did, follow «Удаление» below.

Проверка, можно ли на macOS 27.3 вставлять диктовку без «Обхода защиты системы и приложений»: через свой метод
ввода (InputMethodKit). Вставка работает без разрешений (11–44 мс в TextEdit, Telegram,
Slack), но метод ввода становится третьей раскладкой в переключении, и скрыть его нельзя. Включать его только на время
диктовки не выходит: публичный вызов ждёт 2–5 с, закрытый даёт 120–430 мс и мигание раскладки. Поэтому ждём
entitlement Apple для ассистивных приложений; этот код не в приложении и не собирается вместе с ним.

| файл | что |
|---|---|
| `ime.swift`, `Info.plist` | метод ввода `SorokaSpike` (`com.grshn.inputmethod.SorokaSpike`): по распределённым уведомлениям вставляет текст, промежуточный текст (marked text), заменяет текст перед кареткой, отдаёт каретку и 64 символа слева от неё. В журнал только длины |
| `driver.swift` | `register`, `enable`, `disable`, `list`, `dictate [--delay s] [--wait s] [--mark] [--select-first] <текст>` |
| `imswitch.swift` | переключение для приложения: `on` (включает закрытым `TISEnableInputSourceWithOptions(…, 0x2)`, выбирает, повторяет выбор до подключения), `off <прежний источник>` |
| `timing.swift` | `timing <раунды> [задержка] [пауза] [kick]`: включить → выбрать → подключиться, по этапам |
| `InputMethodBridge.swift`, `app-hooks.diff` | мост из Soroka Dev (Debug) и вызовы в `AppModel`, `DictationField`, `CaretOverlay`, `Setup`, developer settings: `git apply` и файл в `App/Soroka/DevTools/` |

## Безопасность: только для экспериментов

Канал между Soroka и методом ввода не защищён: распределённые уведомления видит и может отправить любой процесс этого
пользователя. Пока метод ввода выбран, любой процесс может вставить текст в поле в фокусе и прочитать 64 символа
перед кареткой, а ответы с текстом рассылаются всем. Ставить прототип только на время опыта и удалять после.
Для продукта нужен канал с проверкой собеседника: XPC Mach-сервис с `setCodeSigningRequirement` (команда
`S4E25ZD72L`, bundle ID Soroka), ответы только по этому соединению, текст никогда не рассылать.

## Сборка и установка

```sh
zsh Tools/inputmethod-spike/build.sh /tmp/imspike
D="$HOME/Library/Input Methods/SorokaSpike.app"
rm -rf "$D" && ditto /tmp/imspike/SorokaSpike.app "$D" && /tmp/imspike/driver register "$D"
```

- Перезаписывать бандл на месте нельзя: ядро помнит подпись старого файла и убивает процесс («Code Signature
  Invalid»). Только удалить и положить заново.
- `imswitch` не класть в бандл метода ввода: LaunchServices считает его запуск запуском метода ввода, и настоящий
  процесс не стартует. Мост ждёт его в `~/Library/Application Support/Soroka/dev/imswitch`.
- Включение закрытым путём не запускает процесс метода ввода: `open -g -j "$D"`.
- В zsh `log` встроенная команда: журнал читать через `/usr/bin/log`.

## Удаление

```sh
/tmp/imspike/driver disable; pkill -x SorokaSpike
rm -rf "$HOME/Library/Input Methods/SorokaSpike.app" "$HOME/Library/Application Support/Soroka/dev"
```
