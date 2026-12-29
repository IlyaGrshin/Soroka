# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Soroka is a native macOS 15+ menu-bar app (Swift 6, SwiftUI + AppKit, Apple M-series; Core ML is the only model runtime, Core AI was removed in 0.2.5): hold a key to dictate into any app, live captions and per-speaker transcripts of calls. Russian first,
English second, everything on-device.
`README.md` has the module layout; `METRICS.md` is the current scoreboard of product metrics (latest value + source);
`plan.md` holds decisions, measurements, the backlog and the UI glossary (end of file); `Bench/README.md` has benchmark how-to and the ANE / export findings; `Tools/RELEASE.md` covers signing,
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
- Network tools (wrangler, notarytool, `soroka-pack install`) fail inside the sandbox («fetch failed»): run them
  unsandboxed. Cloudflare API uploads are capped at 100 MB, hence 95 MiB pack parts and upload retries.
- Workers: `Tools/cloudflare/nest-worker` (soroka-nest: HMAC + custom UA, models; POST /t/v1 opt-in technical metrics →
  Analytics Engine; POST /support/v1 support reports the user sends → Telegram as files; `node --test test/*.test.mjs`) and `Tools/cloudflare/site-worker` (soroka.ilyagrshn.com: the
  static landing in `public/`, `/` Russian and `/en/` English, the onboarding's sky shader and dictation ported to
  WebGL2/JS in `sky.js`/`dictation.js`, version and «Что нового» (the stable releases' `Soroka-<ver>{,.en}.md` notes) injected from the appcast; `/download`: latest DMG by appcast).
  Deploy with `npx wrangler@latest deploy` from the directory.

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
  went with Core AI in 0.2.5; their results stay in plan.md and `Tools/convert/*/RESULTS.md`.
- **TinyASR** (`TinyASREngine`, from 0.2.15): the one non-Core ML runtime, a CPU library in `Packages/SorokaKit/Vendor`
  (`Tools/build_tinyasr.sh`, weights: `Tools/convert/tinyasr/fetch.sh`). Dictation only: small RU/EN models offered instead
  of the large ones (selection codes `ru.compact`, `en.compact`) and UK/DE/FR/ES/IT/PT. `Routing.dictationRoute()` picks the language.
- **Inference.** Core ML only (Core AI removed in 0.2.5, plan.md «Core AI удалён (0.2.5)»): `CoreMLRunner.shared`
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
  `App/Soroka/Generated/NestSecrets.swift` at build time. Key generation and `rm` are done by the user: give them a
  `! …` command.
- UI copy follows the writing guidelines and the glossary at the end of `plan.md` (собеседники, расшифровка, субтитры,
  «Кратко»; no em dash as punctuation, NBSP before units, errors say what to do). System Settings names must match
  macOS 27 exactly (verify against the loctables in `/System/Library/ExtensionKit/Extensions/*Settings*.appex`).
- Motion: the user prefers the existing caret-overlay animation and onboarding steps with a short push (2026-10-10, asked for "simple, smooth"); captions animate only
  the grey→black word solidify. Ask before adding or changing animations.
- Don't publish a release (`publish.sh`) or packs without the user's go-ahead; tag releases `v<version>`.
- A new measurement updates its row in `METRICS.md` (value, date, source run or plan.md section); the old value and the
  story behind the change go to `plan.md`, not there. Never put an estimate in `METRICS.md`.
