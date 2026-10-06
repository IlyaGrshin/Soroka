# Выпуск Soroka

DMG с перетаскиванием в «Программы», подпись Developer ID, нотаризация Apple, обновления Sparkle 2. Модели в DMG не
входят, они скачиваются отдельно.

| что | где |
|---|---|
| bundle ID | Release `com.grshn.soroka` («Soroka»), Debug `com.grshn.soroka.dev` («Soroka Dev», ставится в `/Applications/Soroka Dev.app`), до 0.1.0 был `com.soroka.app`; тестовый стенд `com.grshn.soroka.testhost` |
| команда / подпись | `S4E25ZD72L`; Debug — Apple Development (automatic), Release — `Developer ID Application` (manual, hardened runtime, `--timestamp`) |
| нотаризация | профиль notarytool `soroka-notary` в связке ключей |
| домен | `SOROKA_HOST_DOMAIN` в `project.yml` = `ilyagrshn.com` |
| обновления | `https://soroka-tail.<домен>/appcast.xml` + DMG — публичный бакет R2 `soroka-tail` |
| модели | `https://soroka-nest.<домен>` — Worker перед приватным бакетом R2 `soroka-nest` (`SorokaModelsURL` в Info.plist) |

## Выпустить версию

```sh
zsh Tools/release.sh 0.2.0            # обычный выпуск
zsh Tools/release.sh 0.3.0-beta1 --beta   # только для включивших «Бета-версии»
zsh Tools/release.sh 0.2.0 --skip-notarize # локальная проверка без Apple (Gatekeeper такой DMG не пропустит)
zsh Tools/publish.sh 0.2.0 [--dry-run]     # загрузка в soroka-tail (отдельный шаг)
```

`release.sh` по шагам:

1. Ставит `CFBundleShortVersionString` в `project.yml`. Если версия изменилась, `CFBundleVersion` увеличивается на 1:
   Sparkle сравнивает именно его. Изменение `project.yml` нужно закоммитить.
2. Выполняет `xcodegen`, `xcodebuild archive` (Release) и экспорт с `Tools/ExportOptions.plist` (developer-id, manual).
3. Проверяет `codesign --verify --deep --strict`, Developer ID, timestamp, hardened runtime, bundle ID и версию.
4. Запускает `Bench/scripts/privacy_audit.sh`: сеть разрешена только внутри Sparkle.framework, системный профиль
   выключен, фид идёт по https. Затем `check_budget.py`: приложение ≤ 40 МБ.
5. Нотаризует приложение (`notarytool submit --wait`), выполняет `stapler staple` и `spctl -a -vv`. Копия внутри DMG
   открывается без сети.
6. Собирает DMG: фон `Tools/dmg/background*.png`, расстановка через Finder (`Tools/dmg/layout.applescript`). Без
   доступа к Finder используется сохранённый шаблон `Tools/dmg/DS_Store`. Формат ULFO, подпись Developer ID.
7. Нотаризует DMG, выполняет staple и `spctl -a -t open --context context:primary-signature -vv`. Проверяет, что DMG
   не больше 40 МБ.
8. Если ключ Sparkle есть в связке, запускает `generate_appcast`: подписывает DMG по EdDSA и добавляет запись в
   `dist/updates/appcast.xml` (с `--beta` запись попадает в канал `beta`). Заметки к выпуску кладутся рядом как
   `dist/updates/Soroka-<версия>.md` или `.html` до запуска.

Всё складывается в `dist/` (не в git): `Soroka-<версия>.dmg`, `updates/` (все DMG и appcast — генератор дописывает
appcast, а не переписывает его; если папки нет, он скачивает опубликованный appcast), `notary-*.json` (журналы Apple)
и `release-<версия>.log`.

Фон DMG пересоздаётся командой `swift Tools/dmg/make_background.swift Tools/dmg/`. Координаты значков совпадают в трёх
местах: в этом скрипте, в `layout.applescript` и в окне 640×400.

## Ключи Sparkle (сделать один раз — решает владелец)

Без ключа обновления в приложении выключены: `Updates.isAvailable == false`, кнопки неактивны, сетевых запросов
нет. Ключ создаётся так:

```sh
# после любой сборки пакет уже скачан: dist/build/SourcePackages/artifacts/sparkle/Sparkle/bin
B=dist/build/SourcePackages/artifacts/sparkle/Sparkle/bin
$B/generate_keys          # создаёт пару ed25519, приватный ключ остаётся в связке (сервис https://sparkle-project.org)
$B/generate_keys -p       # печатает публичный ключ
$B/generate_keys -x sparkle_private.key   # резервная копия приватного ключа: хранить офлайн, не в git
```

Публичный ключ записывается в `project.yml` → `SPARKLE_PUBLIC_ED_KEY: "<ключ>"` и коммитится. Пока его там нет,
`release.sh` подставляет ключ из связки сам и напоминает его вписать. Если приватный ключ потерян, уже установленные
копии не примут новые обновления. Порядок смены ключа описан в документации Sparkle (раздел о ротации ключей,
он опирается на ту же подпись Developer ID).

## Публикация

`Tools/publish.sh <версия>` проверяет, что DMG прошёл staple и есть в appcast. Затем загружает в бакет `soroka-tail`
через `npx wrangler r2 object put … --remote` (OAuth-вход wrangler, ключи нигде не хранятся): сначала DMG
(`immutable`, кэш на год), потом `appcast.xml` (кэш 5 минут). С `--dry-run` скрипт только печатает команды. Бакеты,
домены и Worker настраиваются отдельно, вне этих скриптов.

## Приложение

- **Перенос в «Программы»** (`App/Soroka/Distribution/AppMover.swift`, только Release). Работает, если приложение
  запущено с DMG, из Загрузок, после App Translocation или из любого другого места вне `/Applications`. Показывает
  вопрос: «Переместить и перезапустить» / «Не перемещать» (+ «Больше не спрашивать»). Старая копия в «Программах»
  закрывается и уходит в Корзину. Новая копируется без карантина и перезапускается; оригинал из Загрузок уходит в
  Корзину. Если записать в `/Applications` не получилось, приложение объясняет, как перетащить его вручную.
- **Обновления** (`App/Soroka/Distribution/Updates.swift`). `SPUStandardUpdaterController` проверяет обновления раз в
  сутки (`SUScheduledCheckInterval` 86400), без системного профиля. Настройки → О программе: «Проверять обновления
  автоматически», «Бета-версии» (канал `beta` через `allowedChannels`), «Проверить обновления…». Та же кнопка есть в
  меню строки меню. В Debug Sparkle не запускается.
- **Переход на новый bundle ID** (`App/Soroka/Distribution/LegacyDefaults.swift`). При первом запуске под
  `com.grshn.soroka` (или `com.grshn.soroka.dev`), если новый домен настроек пуст, все ключи `com.soroka.app` копируются через CFPreferences:
  онбординг, словарь, настройки, флаги разработчика. Файлы лежат по путям и не переносятся:
  `~/Library/Application Support/Soroka` (звонки, индекс, модели) и `Soroka-Dev`.
- **Разрешения macOS нужно выдать заново, один раз.** TCC привязывает микрофон, мониторинг ввода, универсальный доступ
  и запись системного звука к bundle ID, поэтому онбординг попросит их снова. Старые записи `com.soroka.app` можно
  удалить: `tccutil reset All com.soroka.app`.
