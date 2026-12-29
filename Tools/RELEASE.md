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
| технические метрики | `POST https://soroka-nest.<домен>/t/v1` — тот же Worker → Analytics Engine `soroka_telemetry`, только с согласия пользователя (раздел «Технические метрики») |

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
   `dist/updates/Soroka-<версия>.md` или `.html` до запуска: это русские; английские рядом как
   `Soroka-<версия>.en.md` (в appcast ссылка с `xml:lang="en"`, Sparkle показывает её при английском интерфейсе).
   Те же `.md` сайт показывает в разделе «Что нового» под первым экраном (`/` русские, `/en/` английские), сразу
   после `publish.sh`: без английского файла версии нет на `/en/`. Версии, которых нет в appcast или у которых нет
   заметок на каком-то языке, и переписанные для сайта заметки лежат в
   `Tools/cloudflare/site-worker/src/changelog-archive.json` (он главнее appcast, меняется деплоем сайта).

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

| пакет | состав | скачать / на диске, Core ML (вариант `coreml`, все ОС с 0.2.4) | замороженная база Core AI (для приложений до 0.2.3 на 27) |
|---|---|---|---|
| `core` (всегда) | Silero VAD, Smart Turn, Nemotron 3 Diarization very_low_pal6 | 104.9 / 102.8 МБ, 2 части | 102.8 / 102 МБ, 2 части |
| `ru` | GigaAM v3 e2e_rnnt pal6_v2 + шаг decoder/joint + веса Swift-декодера, front-end | 180.4 / 178.3 МБ, 2 части | 176.2 / 175.8 МБ, 2 части |
| `en` | Parakeet Unified EN v3 (один ANE-ассет: stream + offline) + шаг | 570.4 / 561.3 МБ, 6 частей | 620.8 / 604.5 МБ, 7 частей |
| `tiny-en-uk` (с 0.2.15) | TinyASR: русский, английский, украинский + Silero ONNX | 40.9 / 40.5 МБ, 1 часть | нет |
| `tiny-de-fr` (с 0.2.15) | TinyASR: немецкий, французский + Silero ONNX | 39.8 / 39.2 МБ, 1 часть | нет |
| `tiny-es-it-pt` (с 0.2.15) | TinyASR: испанский, итальянский, португальский + Silero ONNX | 39.8 / 39.1 МБ, 1 часть | нет |
| ещё 34 `tiny-*` (с 0.2.16) | TinyASR: остальные 70 языков, список в `packs.json` | не опубликованы | нет |

`approxBytes` в `packs.json` — размер скачивания из последнего манифеста (приложение показывает его, пока манифест
не загружен); после сборки новых пакетов обновите его вместе с этой таблицей.

Состав задаёт `Packages/SorokaKit/Sources/SorokaDelivery/Resources/packs.json`: файлы Core ML (`.mlmodelc` из
`Tools/convert/<модель>/coreml/out` плюс служебные файлы; пути внутри папки моделей, в последнем компоненте можно `*`,
`exclude` убирает лишнее). Версия пакета — хэш содержимого: неизменённые пакеты не пересобираются, не загружаются
повторно и не скачиваются клиентами заново. Названия: `title`/`detail` по-русски (запасной вариант), `titles`/`details`
— переводы по коду языка (`{"ru": …, "en": …}`); `soroka-pack build` копирует их в манифест, приложение показывает
текст на языке интерфейса. Старые манифесты без этих полей читаются как раньше.

**Манифест: вариант `coreml` и замороженная база Core AI.** Core AI удалён в 0.2.5 (plan.md «Core AI удалён (0.2.5)»),
но тот же `manifest/latest.json` читают и старые копии:

| приложение | что ставит из манифеста |
|---|---|
| 0.2.0 (только 27) и 0.2.1–0.2.3 на 27 | базовую запись пакета: `version`, `files`, `archive`, `installedBytes`, `minAppVersion`, `addOns` (файлы `.aimodel`) |
| 0.2.1–0.2.3 на 26 и 15, 0.2.4 и новее везде | `packs[].runtimes.coreml` (файлы `.mlmodelc`) |

Поэтому каждая запись пакета несёт оба набора. `packs.json` описывает только файлы Core ML: `soroka-pack build`
собирает из них вариант `runtimes.coreml` (своя версия = хэш с пометкой рантайма, архив
`packs/<версия>/<пакет>.coreml.aea.000…`, `minAppVersion` из `packs.json`), а базовую запись каждого пакета копирует
**без изменений** из предыдущего (опубликованного) манифеста: `--previous`, по умолчанию последний собранный
`dist/models/manifest/latest.json`. Без него сборка останавливается, чтобы база не потерялась (у тестового префикса
без истории есть `--no-legacy`). Базовые архивы `.aimodel` больше не собираются и не перезаливаются: их части уже лежат
в R2 (`packs/<версия базы>/<пакет>.aea.000…`), удалять их нельзя, пока живы копии 0.2.0–0.2.3 на 27 (`publish`
проверяет, что они на месте). Если `dist/models` потерян, сначала положите туда опубликованный манифест (скачать через
Worker, проверить подпись `pack_models.sh verify`) или передайте его в `--previous`. У пакета, которого в прошлом
манифесте нет (появился после 0.2.5), базы Core AI не бывает: `soroka-pack` пишет в базу ссылку на тот же вариант с
`minAppVersion` 99.0.0, и старые приложения просят обновиться вместо установки файлов, которые не смогут загрузить.
AOT-добавки (`addOns`) никогда не публиковались (пустые списки), ключ остаётся, потому что его ждут старые
приложения. `minAppVersion` варианта (0.2.1) — первая версия с Core ML для всех моделей; будущая несовместимая смена
формата поднимет его.

**Переход копий 0.2.3 на 27.** В 0.2.5 пакет, установленный старой копией (в `installed-packs.json` у него нет ни одного
`.mlmodelc`), считается не установленным: моделей Core AI приложение не загружает. При запуске оно сразу качает
вариант `coreml` каждого такого пакета (видимая загрузка в меню и онбординге, ~0.86 ГБ за все три) и заменяет им папку
пакета: `.aimodel` и `.aimodelc` удаляются вместе со старой папкой. Кэш Core AI этой копии
(`~/Library/Caches/coreai-cache/<сборка ОС>/<bundle ID>`) и метки `~/Library/Caches/Soroka/aot-guard` удаляются при
каждом запуске, если они есть.

Формат: каждый пакет — Apple Encrypted Archive (`hkdf_sha256_aesctr_hmac__symmetric__none`, AES-CTR + HMAC,
без сжатия: веса не сжимаются, `--compression lzfse` есть). Архив режется на части ≤ 95 МиБ:
`wrangler r2 object put` идёт через API Cloudflare, а тот принимает тело запроса не больше 100 МБ (бесплатный тариф;
части больше обрываются с «fetch failed»). Multipart через S3 API требует отдельного R2-токена. Части
скачиваются подряд в один файл, SHA-256 каждой части проверяется, докачка — через `Range`. `manifest/latest.json`
перечисляет пакеты, файлы, размеры, части и хэши. Он подписан Ed25519 (`latest.json.sig`), без верной подписи
приложение ничего не скачивает. Пути на хосте: база Core AI (заморожена) `packs/<версия>/<пакет>.aea.000…`,
вариант Core ML — `packs/<версия варианта>/<пакет>.coreml.aea.000…`,
`manifest/latest.json` + `.sig`.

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
zsh Tools/install_dev_models.sh            # dev-ссылки: .mlmodelc из Tools/convert/*/coreml/out + служебные файлы (их и пакуем)
zsh Tools/pack_models.sh files             # что войдёт в пакеты (файлы Core ML), размеры
zsh Tools/pack_models.sh build             # → dist/models/packs/…, dist/models/manifest/latest.json(.sig); база Core AI
                                           #   копируется из прежнего dist/models/manifest/latest.json (--previous)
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
   переименованием ставит `models/<пакет>/`. Обновление уже установленного пакета ждёт перед заменой, пока не
   закончатся диктовка, звонок и субтитры. Установленное записывается в `models/installed-packs.json`.

**Автообновление** (`PackUpdater`, решения в `SorokaDelivery/PackAutoUpdate`): через 2 мин после запуска, раз в сутки
и после пробуждения приложение скачивает манифест и, если у установленного пакета есть новая версия варианта `coreml`
для этой Soroka, качает её в фоне между сессиями. Не качает в режиме энергосбережения, на дорогой или ограниченной
сети (URLSession с `allowsExpensiveNetworkAccess = false`), без места на диске и во время первой настройки. Новые
языки не ставит, пакеты с `minAppVersion` новее приложения пропускает. После замены файлов движки перезагружаются
(`modelPacksChanged` + `CoreMLRunner.forgetShared()`). Значит, опубликованный манифест за сутки доходит до
всех запущенных копий: публикуйте пакеты, только когда они проверены. Выключить:
`defaults write com.grshn.soroka packAutoUpdate -bool NO`. Подробности: plan.md, «Автообновление пакетов моделей».

Снятый язык удаляется. `ModelLocator` ищет файл сначала в `models/<путь>` (dev-ссылки), затем в
`models/<пакет>/<путь>`. Без английского пакета английские субтитры и звонки распознаёт Apple SpeechTranscriber,
а автоопределение языка переключается только между установленными языками. `privacy_audit.sh` разрешает
URLSession только в бинаре приложения и только к `SorokaModelsURL` = `https://soroka-nest.<домен фида>`; других
URL в бинаре быть не должно, а из путей кроме моделей допустим только `t/v1` (технические метрики).

## Технические метрики (по согласию)

Приложение раз в сутки отправляет обезличенный отчёт, только если пользователь согласился (онбординг, одно окно для
старых установок, Настройки → О программе). Что входит и что не входит никогда: plan.md, «Технические метрики от
пользователей». Путь `POST https://soroka-nest.<домен>/t/v1`, тот же Worker `Tools/cloudflare/nest-worker`, подпись
как у загрузок плюс хэш тела. Worker проверяет схему и пишет в Workers Analytics Engine, датасет `soroka_telemetry`.
IP, заголовки и тела не хранятся и не логируются.

### Развернуть (решает владелец, без песочницы)

```sh
node --test Tools/cloudflare/nest-worker/test/            # валидатор и маршрут, без сети
cd Tools/cloudflare/nest-worker && npx wrangler@latest deploy
```

Датасет создаётся при первой записи, отдельно настраивать ничего не нужно. `[observability] enabled = false` в
`wrangler.toml` выключает Workers Logs для всего Worker'а. Откат: `npx wrangler@latest rollback`.

### Проверить с Soroka Dev

```sh
defaults write com.grshn.soroka.dev telemetryDev -bool YES   # Debug отправляет только с этим флагом
```

Перезапустить Soroka Dev, Настройки → О программе → включить «Отправлять технические метрики», продиктовать пару
фраз, нажать «Отправить сейчас»: рядом появится `sent` (`retryAt(…)`: сеть или 5xx, `dropped`: Worker отверг отчёт,
смотреть схему). «Что отправляется…» показывает точный JSON следующего и последнего отчёта. Через минуту строки видны
запросом ниже. Выключить: `defaults delete com.grshn.soroka.dev telemetryDev`.

### Читать (SQL API)

Нужны ID аккаунта (`npx wrangler@latest whoami`) и API-токен с правом **Account Analytics: Read**
(dash.cloudflare.com → My Profile → API Tokens). Токен хранить в связке ключей, не в git.

```sh
sql() { curl -s "https://api.cloudflare.com/client/v4/accounts/$CF_ACCOUNT/analytics_engine/sql" \
  -H "Authorization: Bearer $CF_TOKEN" --data "$1"; }

# Что пришло за последний час
sql "SELECT timestamp, blob1 AS kind, blob2 AS name, blob5 AS mac, blob9 AS version, double3 AS n
     FROM soroka_telemetry WHERE timestamp > NOW() - INTERVAL '1' HOUR ORDER BY timestamp DESC LIMIT 50"

# Отпускание клавиши → текст: P50/P95 по модели Mac и версии за 30 дней
sql "SELECT blob5 AS mac, blob6 AS chip, blob9 AS version,
            sum(_sample_interval * double3) AS n,
            quantileWeighted(0.5, double4, _sample_interval * double3) AS p50,
            quantileWeighted(0.5, double5, _sample_interval * double3) AS p95,
            max(double5) AS worst_p95
     FROM soroka_telemetry
     WHERE blob1 = 'latency' AND blob2 = 'dictation.e2e_ms' AND timestamp > NOW() - INTERVAL '30' DAY
     GROUP BY mac, chip, version ORDER BY n DESC"

# Где оказались модели и сколько длилась первая подготовка Neural Engine
sql "SELECT blob2 AS asset, blob3 AS unit, blob5 AS mac, sum(_sample_interval) AS reports,
            sum(_sample_interval * double5) AS cpu_bridged,
            quantileWeighted(0.5, double4, _sample_interval) AS prepare_ms_p50
     FROM soroka_telemetry WHERE blob1 = 'placement' AND double4 >= 0
     GROUP BY asset, unit, mac ORDER BY reports DESC"

# Вставка: Универсальный доступ / буфер обмена / не удалась
sql "SELECT blob2 AS counter, sum(_sample_interval * double3) AS events
     FROM soroka_telemetry WHERE blob1 = 'count' AND blob2 LIKE 'insert.%'
       AND timestamp > NOW() - INTERVAL '30' DAY GROUP BY counter"
```

Каждый отчёт даёт P50/P95 за свой период, поэтому `p50` выше — медиана медиан, взвешенная по числу замеров (близко к
общей медиане при похожих распределениях), а `p95` — типичный P95 отчёта; хвосты смотреть по `worst_p95`.
Раскладка колонок (blob1 kind … blob13 packs, blob14 UUID отчёта, double1 RAM … double6) описана в начале `src/telemetry.js`.
Analytics Engine хранит данные 3 месяца. Все строки одного отчёта имеют общий `blob14` (случайный UUID отчёта);
`index1` у каждой строки свой (UUID:номер), иначе Analytics Engine прореживает строки отчёта при записи.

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
