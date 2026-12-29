# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Soroka is a native macOS 15+ menu-bar app (Swift 6, SwiftUI + AppKit, Apple M-series; Core ML is the only model runtime, Core AI was removed in 0.2.5): hold a key to dictate into any app, live captions and per-speaker transcripts of calls. Russian first,
English second, everything on-device.
`README.md` is for people outside the project; `METRICS.md` is the current scoreboard of product metrics (latest value + source);
decisions, traps, the UI glossary and the backlog are below; `Bench/README.md` has benchmark how-to and the ANE / export findings; `Tools/RELEASE.md` covers signing,
packs, hosts and keys. The user writes in Russian; answer in Russian.

## Commands

```sh
zsh Tools/build_dev.sh [--no-run]          # xcodegen + Debug build → /Applications/Soroka Dev.app, relaunch
cd Packages/SorokaKit && swift test         # all logic tests (Swift Testing), ~3 s, no models loaded
swift test --filter SetupProgressTests      # one suite;  --filter 'SetupProgressTests/<testName>' for one test
swift build -c release && .build/release/soroka-bench <suite> …   # bench CLI (suites: Bench/README.md)
zsh Tools/lint.sh [lint|dead]               # SwiftLint (also runs after every app build) + Periphery dead code
zsh Tools/install_dev_models.sh             # link Core ML exports into ~/Library/Application Support/Soroka/models
zsh Tools/pack_models.sh files|build|verify|publish   # encrypted model packs → R2 soroka-nest
zsh Tools/release.sh <ver> && zsh Tools/publish.sh <ver>   # notarized DMG + appcast → R2 soroka-tail
```

- `Soroka.xcodeproj` is generated from `project.yml` (gitignored except the workspace DerivedData setting): edit
  `project.yml`, then `xcodegen generate`.
- Builds by subagents: `xcodebuild -project Soroka.xcodeproj -target Soroka -configuration Debug ARCHS=arm64 SYMROOT=<scratch>/x.noindex
  OBJROOT=<scratch>/x.noindex/obj`, never the scheme (its post-action overwrites /Applications/Soroka Dev.app).
- Only two apps may exist on the Mac: `/Applications/Soroka.app` (release, `com.grshn.soroka`) and
  `/Applications/Soroka Dev.app` (Debug, `com.grshn.soroka.dev`, own permissions/defaults). Plain `xcodebuild -scheme`
  and Xcode previews write to `~/Library/Developer/Xcode/DerivedData`; use `Tools/build_dev.sh`, remove merged agent
  worktrees, and have the user clear stray DerivedData. Release and Dev quit each other on launch (one instance).
- Debug settings: `defaults write com.grshn.soroka.dev <key> …`. Building the Soroka scheme copies the app to /Applications, building
  the target does not. Bundle ID before 0.1.0 was `com.soroka.app` (settings are migrated on first launch).
- Network tools (wrangler, notarytool, `soroka-pack install`) fail inside the sandbox («fetch failed»): run them
  unsandboxed. Cloudflare API uploads are capped at 100 MB, hence 95 MiB pack parts and upload retries.
- Workers: `Tools/cloudflare/nest-worker` (soroka-nest: HMAC + custom UA, models; POST /t/v1 opt-in technical metrics →
  Analytics Engine; POST /support/v1 support reports the user sends → Telegram as files; `node --test test/*.test.mjs`) and `Tools/cloudflare/site-worker` (soroka.ilyagrshn.com: the
  static landing in `public/`, `/` Russian and `/en/` English, the onboarding's sky shader and dictation ported to
  WebGL2/JS in `sky.js`/`dictation.js`, version and «Что нового» (the stable releases' `Soroka-<ver>{,.en}.md` notes) injected from the appcast; `/download`: latest DMG by appcast).
  Deploy with `npx wrangler@latest deploy` from the directory.

## Layout

```
App/Soroka/              menu-bar app: dictation (AppModel), calls (CallController), HUD, captions, calls list,
                         vocabulary learned from corrections (Vocabulary, CorrectionReadback);
                         Distribution/: Sparkle updates, move to /Applications, settings migration
App/SorokaTestHost/      text field that timestamps insertions (automated latency stand)
Packages/SorokaKit/      all logic, SwiftPM:
  SorokaCore             timestamps, languages, transcription types, App Nap activity holder, first-run setup status
  SorokaMetrics          TraceContext, latency histograms, signposts, budgets, perf reports, support report
  SorokaAudio            warm mic with pre-roll, process-tap capture, event-driven call monitor, VAD, ring buffer, tee
  SorokaInference        `CoreMLRunner`s (`.mlmodelc`, shared per asset, CPU bridge while the
                         ANE compiles, step sessions on preallocated MLMultiArrays), log-mel frontend,
                         engines: GigaAM e2e_rnnt, Parakeet Unified EN (offline + streaming), Apple SpeechTranscriber (26+),
                         TinyASR (CPU, small models: RU/EN alternative + every other language),
                         Silero VAD, Smart Turn, Nemotron 3 Diarization, RU/EN language ID from decoder confidence
  SorokaPipelines        push-to-talk pipeline: incremental segments, speculative tail, live events; per-press
                         dictation config; the insertion session (live insertion into the field, app and bench)
  SorokaCalls            per-role call transcription, post-call pass, live captions, storage, export
  SorokaText             filler removal, insertion formatting, replacements, insertion read-back, correction diff
                         (CorrectionLearning: word pairs from the user's edits, sounds-alike filter, counts, block list)
  SorokaInput            dictation key monitor (Fn or right ⌥/⌘) and what each key event means, text insertion
                         (AX → pasteboard), caret locator
  SorokaRouter           routing.json (task × language × condition → model), ModelRouter, power/thermal/memory monitor
  SorokaDelivery         model packs: packs.json, signed manifest, install plan, AEA archives, ModelDownloader,
                         migration of packs an app up to 0.2.3 installed for Core AI → their `coreml` variant
  SorokaTelemetry        opt-in technical metrics: daily aggregate of PerfRecorder values, schema 1, consent-gated send
  SorokaNest             model host requests shared by delivery and telemetry: HMAC signer, session configuration, hex
  SorokaPack             soroka-pack CLI: builds / verifies / test-installs packs (Tools/pack_models.sh)
  SorokaBench            soroka-bench CLI
Tools/release.sh         signed + notarized DMG and appcast (Tools/RELEASE.md); Tools/publish.sh uploads it
Tools/convert/<model>/   Core ML exporters (<model>/coreml, coremltools) + parity probes vs PyTorch + RESULTS.md
Bench/                   manifests, scripts (fetch, score, summarize, gates), results (gitignored)
```

## Architecture (big picture)

- **App ↔ package split.** `App/Soroka` is orchestration and UI only: `AppModel` (dictation lifecycle, hotkey loop,
  engine prepare, background prewarm), `CallController` (calls, captions, post-call pass), `ModelDelivery` (pack
  installs), `ModelPreparation` + `SetupProgress` (one first-run wait: download + Neural Engine preparation). All logic
  lives in `Packages/SorokaKit`; the bench CLI runs the same pipelines as the app, so measure there.
- **Routing.** `Bench/cells.json` (measured cells) → `Bench/scripts/make_routing.py` →
  `SorokaRouter/Resources/routing.json`: task × language × condition (normal / lowPower / hot / lowMemory) → model +
  compute unit; pick the fastest variant within δ of the best quality. Change the cell, regenerate, update
  RouterTests. `App/Soroka/Routing.swift` maps a route to engine files via `ModelLocator`/`ModelLayout`
  (`models/<path>` dev symlinks win over `models/<pack>/<path>` downloaded packs).
- **Shipped models:** GigaAM v3 e2e_rnnt pal6_v2 (RU, ANE, Swift hybrid decoder), Parakeet Unified EN v3 (one shared
  ANE asset: offline + 560 ms streaming), Nemotron 3 Diarization very_low_pal6 (0.64 s; live + post-call speakers), Silero VAD,
  Smart Turn (off by default). Language ID comes from recognizer confidence. Exporters: `Tools/convert/<model>/coreml/`
  (uv, coremltools → `<name>.mlmodelc`, `--only aux` writes the side files), parity probes against PyTorch in
  `coreml_probe/` (Tools/convert/README.md). The Core AI-only reference models (Whisper, pyannote, LS-EEND, GigaAM CTC)
  went with Core AI in 0.2.5; their results stay in `Tools/convert/*/RESULTS.md`.
- **TinyASR** (`TinyASREngine`, from 0.2.15): the one non-Core ML runtime, a CPU library in `Packages/SorokaKit/Vendor`
  (`Tools/build_tinyasr.sh`, weights: `Tools/convert/tinyasr/fetch.sh`). Dictation only: small RU/EN models offered instead
  of the large ones (selection codes `ru.compact`, `en.compact`) and the only model
  of every other language (`Language`: raw value = locale identifier, script variants are separate cases, `tinyASRCode` = the
  library's code). `Routing.dictationRoute()` picks the language. A new language needs: `Language`, `RouteLanguage`, a pack in
  `packs.json`, a model and a cell in `Bench/cells.json`, its routing cells. Splice new cells into `routing.json`: a wholesale
  `make_routing.py` run changes old cells, whose runs are gone. `Language.isLessAccurate` («Чаще ошибается») follows the measured
  WER (≥ 15%, or CER ≥ 10% without spaces). `LanguageSuggestions` preselects from system languages and keyboards.
- **Inference.** Core ML only (Core AI removed in 0.2.5): `CoreMLRunner.shared`
  hands out runners (`.mlmodelc`; routing and engines name the `.mlmodelc` directly). Specialization: `.standard` on the
  Neural Engine, `.fastPrediction` on CPU-only loads (`CoreMLSpecialization`). Shared runner per asset, serialized
  `run`, preallocated IO buffers, `ModelLoadEvents`; engines go through a priority-aware, cancellable `AsyncGate` so
  stale live passes never delay the dictation tail. A CPU bridge serves dictation while the ANE model compiles
  (`ANECompileLog`). Step decoders (`CoreMLRNNTStep` for GigaAM, `CoreMLTransducerStep` for Parakeet, Silero's
  `CoreMLSileroStep`) call `prediction` on preallocated MLMultiArrays.
- **Dictation pipeline** (`SorokaPipelines/DictationPipeline`, an actor): mic ring buffer with pre-roll → VAD
  segments recognized while the key is held → speculative tail on release → streaming partials (0.32 s) → live
  insertion of stable words (`SorokaText/LiveInsertion`) → `SorokaInput/TextInserter` (AX, then pasteboard ⌘V fallback
  for Electron) and the caret overlay (`App/Soroka/Views/CaretOverlay`). Real-time audio callbacks are lock-free
  (SPSC ring + atomics, no allocation).
- **Hotkey.** `FnKeyMonitor`: Fn via IOHIDManager (Apple top-case usage page 0xFF/0x03, needs Input Monitoring;
  macOS 27 sends no CGEvent when 🌐 is set to «действие не требуется»), right ⌥/⌘ via an active CGEvent tap that needs
  only Accessibility.
- **Calls.** System audio uses the global process tap (a per-bundle-ID tap gets no audio from browsers); mic = «Я»,
  tap = собеседники. Only text is stored (`CallStore`, FTS index); audio spools to a temp file and is deleted after
  the post-call pass.
- **Delivery.** `SorokaDelivery/Resources/packs.json` declares packs (core / ru / en / tiny-*) and their files;
  `soroka-pack build` publishes them as each pack's `runtimes.coreml` variant (own version and archive, `minAppVersion`)
  in an Ed25519-signed manifest, and copies each pack's legacy base entry (the frozen Core AI files that apps up to
  0.2.3 install on 27) unchanged from the published manifest: never drop or rebuild it (Tools/RELEASE.md «Модели»). The
  app installs only the `coreml` variant, verifies the signature, rejects older manifests (rollback guard) and downloads
  with Range resume through the HMAC Worker. Packs an app up to 0.2.3 installed for Core AI count as not installed and
  get their `coreml` variant as a visible run right at launch (`RuntimeMigration`, `ModelDelivery.migrateRuntimeIfNeeded`).
  Updates: Sparkle 2 (Release only, daily, beta channel).
- **Localization.** Russian literals in code are the String Catalog keys (`App/Soroka/Localizable.xcstrings`, plus a
  catalog per SorokaKit target used via `bundle: .module`); every new user-facing string needs an English translation
  in the catalog. Changing Russian text changes the key. Dev-only diagnostics use `Text(verbatim:)` / `"…" as String`.

## Rules that aren't obvious from the code

- Deployment target is macOS 15: anything newer goes behind `if #available`. Liquid Glass via `App/Soroka/Views/GlassCompat.swift`
  (`glassBackground`, `glassButtonStyle`, `makeGlassPanelBackground`: materials and bordered buttons on 15); Apple
  SpeechTranscriber is 26+ (`SpeechTranscriberEngine.isSupported` is false on 15, English then needs the EN pack).
- ANE: compile models one at a time (Core ML loads on the ANE go through one gate; in scripts and bench runs start one
  cold compile at a time, under a timeout); a full-graph ANE compile can hang the whole Mac, and after a forced reboot
  the compiler cache may serve corrupt programs. A cold-cache bench run needs a fresh binary name (Core ML caches per
  process name). Read `Bench/README.md` findings before exporting or palettizing (fp16 LUTs, Linear→1×1 conv, constant
  chunk masks, fp16 lengths, time-last masks).
- Never log keystrokes, recognized/inserted text or audio (os_log or files); DevTools capture is opt-in and local.
- Secrets live in the login keychain (`soroka-nest-hmac`, `soroka-pack-key`, `soroka-manifest-signing`, the Sparkle
  key, notarytool profile `soroka-notary`); `Tools/gen_nest_secrets.sh` writes the gitignored
  `App/Soroka/Generated/NestSecrets.swift` at build time (`SOROKA_NEST_KEYS=NO`: empty keys, downloads off). These
  keys ship in every release and only keep scrapers away; trust in a pack comes from the manifest's signature and SHA-256. Key generation and `rm` are done by the user: give them a
  `! …` command.
- UI copy follows the writing guidelines and the glossary under «Interface copy» (собеседники, расшифровка, субтитры,
  «Кратко»; no em dash as punctuation, NBSP before units, errors say what to do). System Settings names must match
  macOS 27 exactly (verify against the loctables in `/System/Library/ExtensionKit/Extensions/*Settings*.appex`).
- Motion: the user prefers the existing caret-overlay animation and onboarding steps with a short push (2026-10-10, asked for "simple, smooth"); captions animate only
  the grey→black word solidify. Ask before adding or changing animations.
- Don't publish a release (`publish.sh`) or packs without the user's go-ahead; tag releases `v<version>`.
- A new measurement updates its row in `METRICS.md` (value, date, source run); the old value and the
  story behind the change go in the commit message, not there. Never put an estimate in `METRICS.md`.

## Decisions in force

What was decided and why, where the code alone doesn't say. Change one only with a new measurement or the owner's word.

**Product**
- Dictation quality comes first; calls are secondary and Debug-only (`Features.calls`). Never tune a shared setting for calls alone.
- GigaAM and Parakeet stay the first choice over TinyASR: on a distant microphone (Golos farfield) TinyASR makes about
  twice the errors. A small and a large model of one language exclude each other; the ticked one is used.
- No on-the-fly language detection in dictation: the user picks the dictation language. Unticking a language keeps its
  files, deleting is explicit, the last model can't be deleted.
- No Whisper (25–100× slower than GigaAM, 1.5–3.5× the errors on live Russian speech), no Apple dictation for Russian
  (WER 12 on FLEURS-ru, no punctuation; re-measure when Apple ships a new `siri.asr.assistant.ru_RU` asset). Apple
  Foundation Models have no Russian (macOS 27.0).
- No noise suppression before recognition: it raises the error rate.
- Settings stay one short page; everything else goes to `DeveloperSettingsView` (Dev only). Fillers are always removed.

**Text insertion**
- Words go into the field once two hypotheses agree on them, minus the last one (hold 1), a comma after two more settled
  words. Inserting by decoder confidence (`confidentWords`, off) was faster at P50 but diverged more and was worse at P95 on
  real speech. After a divergence nothing more is inserted until the segment ends: that is the P95 to improve.
- Order of text stages: fillers → replacements → `InsertionFormatter` (style) → voice commands → snippets. A snippet's text
  is never restyled. A stage must give a prefix the same form as the full text, or live insertion diverges.
- Voice commands and good snippet phrases have 2+ words; single ones («точка», «тире») are ordinary speech. A new line is
  `\n`, never the Return key, which sends in messengers.
- Replacement priority: the user's own → learned from corrections → built-in. Built-in terms get recognition bias 1.25, the
  user's 3; at 3 the built-in list cuts words short. Built-in words that are also ordinary Russian words are left out or
  need a preposition before them (`BuiltinVocabulary`).
- Post ⌘V to `.cgAnnotatedSessionEventTap`: at the HID level our own tap would take it for a chord and cancel the dictation.
- Pasteboard entries carry the nspasteboard.org transient / concealed markers, so clipboard managers skip them.

**Microphone and sound**
- Automatic choice records the built-in microphone when the input is a Bluetooth headset: its microphone switches the
  headset to the hands-free profile (slow first buffer, phone-quality music). With the lid closed: the first wired input.
- Bluetooth input runs on bare AUHAL (`HALMicInput`), others on `AVAudioEngine` bound to the device itself (unbound, it
  builds an input+output aggregate, wakes the speakers and loses ~23 ms of speech). Take the sample rate from the device's own
  stream: an engine connected at a wrong rate runs but delivers no buffers.
- Never read or set private Bluetooth properties: reading them crashed coreaudiod. Set a Bluetooth output's volume in one
  step: AirPods count each fade step as a manual change. No warm microphone for Bluetooth, it only prolongs the profile.
- The "microphone is silent" hint appears only if the input gave no sound at all since the capture began: noise
  suppressors output exact zeros in pauses. For Bluetooth it waits 2 s.
- The VAD input is normalized (`normalizeVADInput`), the recognizer gets the original audio. Without it quiet speech lost the
  end of phrases, since a tail without detected speech is not recognized.

**Models**
- Core ML everywhere, no second runtime: equal latency within 5 %, and one corrupt entry in the system-wide ANE cache broke
  the model for every app on Core AI.
- The GigaAM decoder stays `hybrid` (token-identical to the model); an LSTM in Swift was 1.2 ms faster but changed texts.
- The CPU bridge covers all functions; its compiled programs (2–4 GB) are deleted after the switch to the ANE
  (`CoreMLProgramCache`). Low disk space makes macOS purge the Core ML cache too: the next launch then recompiles.
- Speaker labels: Nemotron at 0.64 s, live and post-call, one asset. Same-speaker gaps under 1 s are bridged only post-call.
- Smart Turn and the text cue (`turnTextCue`) stay off until tested on real hesitations; all test ones were synthetic.
- No LLM edits dictated text: up to 1.7B they broke meaning or, behind a guard, gained 1 point over a word list for ~1 GB
  (`Tools/convert/textmodel/results.md`).

**Delivery**
- Parts download one after another: parallel ranges gave no speedup. Installed packs update in the background (daily), files are
  swapped only between sessions (`swapGate`), a new language is never installed on its own. Publish packs before the app
  version that needs them.
- A new pack ID is not reported by metrics until `TelemetryRules.packIDs`, the schema and the Worker know it.

**Privacy**
- The contract for technical metrics is in `TelemetryPayload.swift`: consent only, no install ID, no per-app breakdown. A new
  field means a new schema version in the app and the Worker. In onboarding «Отправлять» is preselected and leaving the
  page keeps it (owner's decision, 2026-10-10); closing the one-time prompt means no.
- The support report goes to Telegram as a file, the Worker stores nothing. The microphone's name is left out (it often holds
  the owner's name); the log covers only the current launch.
- Learning from corrections reads the field through Accessibility, keeps word pairs only, never the text around them.

## macOS traps

- **27.3 renamed the Accessibility permission** (`AXIsProcessTrusted`) to «Обход защиты системы и приложений» / System & App
  Protection Override; «Универсальный доступ» there is only for apps with Apple's assistive entitlement. Copy switches on
  `AccessibilityGrant.isProtectionOverride`. ⌘V posting is granted together with it, so the paste fallback needs it too.
  Decision: keep the permission and apply for the entitlement once Apple publishes the terms. "Copied, press ⌘V" was rejected (no
  live insertion). An own input method works without permissions but is shelved: it shows up as a third keyboard layout and
  can't be hidden (`Tools/inputmethod-spike`).
- `AXUIElement` calls without their own timeout wait 6 s: cap them (`TextInserter.capMessagingTimeouts`).
- App Nap: hold an activity (`ActivityAssertion`) only during work, nothing when idle; listen to Core Audio events, don't poll.
- Never tested on a real macOS 15 or 26, nor on M1–M3: the ANE compiler, the Core ML cache layout and the names in System
  Settings may differ there.
- No AirPods studio-quality recording on the Mac: `bluetoothHighQualityRecording` is unavailable on macOS.

## Interface copy

Russian: address the user as «вы», imperative for actions, up to ~20 words per sentence, no «просто / очень / легко». No dash or
hyphen as punctuation (only in ranges «5–10»), «…» for waiting states, NBSP before units («200 мс»), «ёлочки», bold only for names
of interface elements. An error says what happened and what to do.
English: the same rules; sentence case for labels, toggles and headings, title case for buttons and menu items (“Check for
Updates…”); buttons are verbs; curly quotes for element names, bold for System Settings paths.

| Term | English | Meaning / not used |
|---|---|---|
| диктовка, клавиша диктовки | dictation, dictation key | |
| запись звонка, записать звонок | call recording, record a call | |
| расшифровка | transcript | not «транскрипт» |
| реплика | line | one line of a transcript |
| субтитры | captions | not «живые субтитры» |
| собеседник, собеседники | the other people on the call; labels: Others, Speaker 1 | not «говорящий», «спикер» |
| участник | participant | any voice, including «Я» / Me |
| кратко | Summary | not «саммари» |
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

## Backlog

Checked against the code when `CLAUDE.md` took this list over; "verify" means a guess from reading code.

- **Key:** Fn on the second usage page (0xFF01/0x03); a dictation stuck without a key-up (Secure Input, keyboard unplugged, sleep:
  recreate the tap and HID on wake); no maximum hold time; a failed `IOHIDManagerOpen` is only logged; right ⌥ + click starts a
  dictation; a press while the previous dictation is processed is lost.
- **Insertion:** Rectangle resets `AXEnhancedUserInterface` in Chromium (verify); the ⌘V key code is fixed, wrong on Dvorak; show
  which app holds Secure Input; how single-line fields take `\n` is untested.
- **Calls (Dev):** a crash mid-call leaves the audio in `tmp/soroka-call-*.f32` and loses live segments, which breaks "only text is
  stored"; changing the output device mid-call; no echo cancellation; `CallSession` refactoring.
- **«Кратко»:** summaries with LFM3-1.7B, post-call, in the background, as a separate ~1 GB pack. Quality first: 0 critical errors
  on 3 synthetic and 2–3 real calls. Qwen3-4B passed but is too big (~2.3 GB).
- **Settings → «Анимация»** (`SettingsKey.animation`) is hidden: turning it off did not stop the animations.
- **Voice editing** («удали последнее»); rich text and variables in snippets.
- **Refactoring:** a model provider in SorokaKit (route + models root → engine).
- **Bench:** `Bench/baselines` were recorded on Core AI (`@coreai:` keys): re-record on Core ML before trusting `perf_gate.py`.
