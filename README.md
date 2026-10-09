# Soroka

Private, on-device dictation (hold Fn → text appears in any app while you speak) and call transcription for macOS 15 and later.
Russian first, English second. Audio and text never leave the Mac: every model runs locally on Apple Core ML
(macOS 15, 26 and 27; Core AI on 27 only behind a developer override), on the ANE / CPU / GPU. Network access: the Sparkle update check (Release builds, daily, no system profile) and the model
packs the user picks in «Языки» (signed manifest + encrypted archives from `soroka-nest`, no identifiers), and,
only if the user agreed, one anonymous technical-metrics report a day (latency percentiles, counts, Mac model and
versions; never text, audio or identifiers) to `soroka-nest` `/t/v1` (plan.md «Технические метрики от пользователей»).

Current metrics (latency, quality, sizes, with sources): [`METRICS.md`](METRICS.md).
Plan, decisions and benchmark results: [`plan.md`](plan.md). Benchmark how-to and Core AI findings: [`Bench/README.md`](Bench/README.md).

## Layout

```
App/Soroka/              menu-bar app: dictation (AppModel), calls (CallController), HUD, captions, calls list,
                         vocabulary learned from corrections (Vocabulary, CorrectionReadback);
                         Distribution/: Sparkle updates, move to /Applications, settings migration
App/SorokaTestHost/      text field that timestamps insertions (automated latency stand)
Packages/SorokaKit/      all logic, SwiftPM:
  SorokaCore             timestamps, languages, transcription types, App Nap activity holder
  SorokaMetrics          TraceContext, latency histograms, signposts, budgets, perf reports
  SorokaAudio            warm mic with pre-roll, process-tap capture, event-driven call monitor, VAD, ring buffer, tee
  SorokaInference        model runners behind `ModelRuntime`: Core ML (every OS; `.mlmodelc` siblings of every shipped
                         model, CPU bridge, step sessions on preallocated MLMultiArrays) and Core AI (macOS 27, only
                         with `SOROKA_RUNTIME=coreai` or for packs not yet migrated; validated inputs, buffer reuse,
                         cache recovery), log-mel frontend,
                         engines: GigaAM e2e_rnnt, Parakeet Unified EN (offline + streaming), Apple SpeechTranscriber (26+),
                         Silero VAD, Smart Turn, Nemotron 3 Diarization, RU/EN language ID from decoder confidence
  SorokaReference        bench-only reference models, not in the app: pyannote, LS-EEND, embedding labeller, Whisper
  SorokaPipelines        push-to-talk pipeline: incremental segments, speculative tail, live events
  SorokaCalls            per-role call transcription, post-call pass, live captions, storage, export
  SorokaText             filler removal, insertion formatting, replacements, insertion read-back, correction diff
                         (CorrectionLearning: word pairs from the user's edits, sounds-alike filter, counts, block list)
  SorokaInput            dictation key monitor (Fn or right ⌥/⌘), text insertion (AX → pasteboard), caret locator
  SorokaRouter           routing.json (task × language × condition → model), ModelRouter, power/thermal/memory monitor
  SorokaDelivery         model packs: packs.json, signed manifest, install plan, AEA archives, ModelDownloader,
                         runtime migration (Core AI packs on 27 → their `coreml` variant)
  SorokaTelemetry        opt-in technical metrics: daily aggregate of PerfRecorder values, schema 1, consent-gated send
  SorokaPack             soroka-pack CLI: builds / verifies / test-installs packs (Tools/pack_models.sh)
  SorokaBench            soroka-bench CLI
Tools/release.sh         signed + notarized DMG and appcast (Tools/RELEASE.md); Tools/publish.sh uploads it
Tools/convert/<model>/   Python exporters to .aimodel (coreai-torch / coreai-opt) + parity checks + RESULTS.md
Bench/                   manifests, scripts (fetch, score, summarize, gates), results (gitignored)
```

## Build & run

```sh
xcodegen generate
xcodebuild -project Soroka.xcodeproj -scheme Soroka build       # app
(cd Packages/SorokaKit && swift test && swift build -c release) # package + soroka-bench
zsh Tools/install_dev_models.sh                                 # link converted models for the app
zsh Tools/pack_models.sh build && zsh Tools/pack_models.sh publish  # model packs → R2 (Tools/RELEASE.md «Модели»)
```

Bundle ID `com.grshn.soroka` (was `com.soroka.app`: settings are migrated on first launch, macOS permissions must be
granted once more). Debug builds are a separate app "Soroka Dev" (`com.grshn.soroka.dev`, `/Applications/Soroka Dev.app`) with own permissions and settings: `defaults write com.grshn.soroka.dev <key> …`.

## Release

```sh
zsh Tools/release.sh 0.2.0 [--beta] [--skip-notarize]   # archive → Developer ID → notarize → DMG → appcast, into dist/
zsh Tools/publish.sh 0.2.0 [--dry-run]                   # upload DMG + appcast to R2 bucket soroka-tail
```

Details, Sparkle keys and the update/model hosts (`soroka-tail` / `soroka-nest` on `SOROKA_HOST_DOMAIN`):
[`Tools/RELEASE.md`](Tools/RELEASE.md).

Models are produced by `Tools/convert/*` (see each `RESULTS.md`); large files are not in git.
