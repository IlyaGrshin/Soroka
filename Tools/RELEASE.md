# Выпуск Soroka

DMG с перетаскиванием в «Программы», подпись Developer ID, нотаризация Apple, обновления Sparkle 2. Модели в DMG не
входят, они скачиваются отдельно (раздел «Модели»).

| что | где |
|---|---|
| bundle ID | Release `com.grshn.soroka` («Soroka»), Debug `com.grshn.soroka.dev` («Soroka Dev», ставится в `/Applications/Soroka Dev.app`), до 0.1.0 был `com.soroka.app`; тестовый стенд `com.grshn.soroka.testhost` |
| команда / подпись | `S4E25ZD72L`; Debug — Apple Development (automatic), Release — `Developer ID Application` (manual, hardened runtime, `--timestamp`) |
| нотаризация | профиль notarytool `soroka-notary` в связке ключей |
| домен | `SOROKA_HOST_DOMAIN` в `project.yml` = `ilyagrshn.com` |
| обновления | `https://soroka-tail.<домен>/appcast.xml` + DMG — публичный бакет R2 `soroka-tail` |
| ссылка для людей | `https://soroka.<домен>/download` — Worker `soroka-site` (`Tools/cloudflare/site-worker`) отдаёт последний стабильный DMG из `soroka-tail` по appcast.xml, `/download/beta` — с бета-каналом; после `publish.sh` ничего обновлять не нужно |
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
# после любой сборки пакет уже скачан: dist/build.noindex/SourcePackages/artifacts/sparkle/Sparkle/bin
B=dist/build.noindex/SourcePackages/artifacts/sparkle/Sparkle/bin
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

## Модели

Модели не входят в DMG. Онбординг (шаг «Языки») и Настройки → Модели скачивают пакеты с
`https://soroka-nest.<домен>` — Worker `Tools/cloudflare/nest-worker` перед приватным бакетом R2 `soroka-nest`.

| пакет | состав | скачать / на диске (0.2.0, 2026-10-06) | AOT h16g (отложено) |
|---|---|---|---|
| `core` (всегда) | Silero VAD, Smart Turn, Nemotron 3 Diarization low_pal6 | 102.8 / 102 МБ, 2 части | +16 МБ |
| `ru` | GigaAM v3 e2e_rnnt pal6_v2 + шаг decoder/joint + веса Swift-декодера, front-end | 176.2 / 175.8 МБ, 2 части | +205 МБ |
| `en` | Parakeet Unified EN v3 (один ANE-ассет: stream + offline) + шаг | 620.8 / 604.5 МБ, 7 частей | +684 МБ |

Состав задаёт `Packages/SorokaKit/Sources/SorokaDelivery/Resources/packs.json` (пути внутри папки моделей, в
последнем компоненте можно `*`, `exclude` убирает лишнее). Новое имя файла Parakeet меняет только этот файл. Версия
пакета — хэш содержимого: неизменённые пакеты не пересобираются, не загружаются повторно и не скачиваются клиентами
заново. `<name>.<arch>.aimodelc` рядом с `<name>.aimodel` становится отдельной AOT-добавкой; приложение берёт её,
только если `AIModel.deviceArchitectureName` совпадает. Устаревшая (`sourceHash` ≠ `main.hash`) пропускается.
Названия: `title`/`detail` по-русски (запасной вариант), `titles`/`details` — переводы по коду языка
(`{"ru": …, "en": …}`); `soroka-pack build` копирует их в манифест, приложение показывает текст на языке интерфейса.
Старые манифесты без этих полей читаются как раньше.

Формат: каждый пакет — Apple Encrypted Archive (`hkdf_sha256_aesctr_hmac__symmetric__none`, AES-CTR + HMAC,
без сжатия: веса не сжимаются, `--compression lzfse` есть). Архив режется на части ≤ 95 МиБ:
`wrangler r2 object put` идёт через API Cloudflare, а тот принимает тело запроса не больше 100 МБ (бесплатный тариф;
части больше обрываются с «fetch failed»). Multipart через S3 API требует отдельного R2-токена. Части
скачиваются подряд в один файл, SHA-256 каждой части проверяется, докачка — через `Range`. `manifest/latest.json`
перечисляет пакеты, файлы, размеры, части и хэши. Он подписан Ed25519 (`latest.json.sig`), без верной подписи
приложение ничего не скачивает. Пути на хосте: `packs/<версия>/<пакет>.aea.000…`, AOT —
`packs/<версия>/<пакет>.<arch>.<хэш>.aea.000`, `manifest/latest.json` + `.sig`.

### Ключи (один раз — решает владелец)

```sh
zsh Tools/pack_models.sh keys
```

Команда создаёт в связке ключей `soroka-pack-key` (AES-ключ пакетов, hex) и `soroka-manifest-signing` (приватный
ключ Ed25519, base64) и печатает публичный ключ. Его нужно вписать в `project.yml` → `SOROKA_MANIFEST_PUBLIC_KEY`
и закоммитить. Обе записи стоит сохранить офлайн. `soroka-nest-hmac` уже есть (секрет Worker'а `NEST_HMAC_KEY`).
В приложение ключи попадают на этапе сборки: фаза «Model host keys» (`Tools/gen_nest_secrets.sh`) пишет их из связки
в `App/Soroka/Generated/NestSecrets.swift`. Файл в `.gitignore`, байты замаскированы. Это защита от случайных
скачиваний, а не DRM. Если записи нет, Debug читает связку при запуске. Без ключей экран «Языки» сообщает, что
загрузка не настроена.

### Собрать и опубликовать

```sh
zsh Tools/install_dev_models.sh            # dev-ссылки на Tools/convert/*/out (их и пакуем)
zsh Tools/pack_models.sh files             # что войдёт в пакеты, размеры, AOT
zsh Tools/pack_models.sh build             # → dist/models/packs/…, dist/models/manifest/latest.json(.sig)
zsh Tools/pack_models.sh verify            # подпись против SOROKA_MANIFEST_PUBLIC_KEY
zsh Tools/pack_models.sh publish --dry-run # что будет загружено
zsh Tools/pack_models.sh publish           # недостающие части (HEAD через Worker), затем манифест
```

Сначала загружаются части, потом манифест: клиенты видят новую версию, только когда все части на месте. Старые
`packs/<версия>/` можно удалить, когда ни один выпуск на них не ссылается
(`npx wrangler@latest r2 object delete soroka-nest/<путь> --remote`). Проверка без приложения:
`soroka-pack install --base https://soroka-nest.<домен> --models /tmp/m --languages ru --public-key <ключ>`
(ключи — в переменных `SOROKA_NEST_HMAC` / `SOROKA_PACK_KEY`).

### В приложении

`SorokaDelivery.ModelDownloader` (actor) делает следующее:

1. Проверяет подпись манифеста.
2. Строит план по выбранным языкам. `core` ставится всегда; если пакету нужна более новая Soroka (`minAppVersion`),
   план сообщает об этом.
3. Проверяет свободное место.
4. Качает через URLSession (ephemeral, без cookies и кэша). В запросе только `User-Agent: Soroka/<версия>`,
   `X-Soroka-Time` и `X-Soroka-Auth`, без идентификаторов. При сбое повторяет с паузой 1, 2, 4… с; пауза и отмена
   сохраняют или удаляют `models/.downloads`.
5. Расшифровывает и распаковывает архив в `models/.staging`, сверяет список файлов и размеры, затем одним
   переименованием ставит `models/<пакет>/`. Установленное записывается в `models/installed-packs.json`.

Снятый язык удаляется. `ModelLocator` ищет файл сначала в `models/<путь>` (dev-ссылки), затем в
`models/<пакет>/<путь>`. Без английского пакета английские субтитры и звонки распознаёт Apple SpeechTranscriber,
а автоопределение языка переключается только между установленными языками. `privacy_audit.sh` разрешает
URLSession только в бинаре приложения и только к `SorokaModelsURL` = `https://soroka-nest.<домен фида>`; других
URL в бинаре быть не должно.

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
