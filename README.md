# Soroka

Private, on-device dictation (hold Fn → text appears in any app while you speak) and call transcription for macOS 27.
Russian first, English second. No network: every model runs locally on Apple Core AI (ANE / CPU / GPU).

Plan, decisions and benchmark results: [`plan.md`](plan.md). Benchmark how-to and Core AI findings: [`Bench/README.md`](Bench/README.md).

## Layout

```
App/Soroka/              menu-bar app: dictation (AppModel), calls (CallController), HUD, captions, calls list
App/SorokaTestHost/      text field that timestamps insertions (automated latency stand)
Packages/SorokaKit/      all logic, SwiftPM:
  SorokaCore             timestamps, languages, transcription types
  SorokaMetrics          TraceContext, latency histograms, signposts, budgets, perf reports
  SorokaAudio            warm mic with pre-roll, process-tap capture, call detector, VAD, ring buffer, tee
  SorokaInference        Core AI runner (validated inputs, buffer reuse, cache recovery), log-mel frontend,
                         engines: GigaAM e2e_rnnt, Parakeet Unified EN (offline + streaming), Apple SpeechTranscriber,
                         Silero VAD, Smart Turn, Nemotron 3 Diarization, RU/EN language ID from decoder confidence
  SorokaReference        bench-only reference models, not in the app: pyannote, LS-EEND, embedding labeller, Whisper
  SorokaPipelines        push-to-talk pipeline: incremental segments, speculative tail, live events
  SorokaCalls            per-role call transcription, post-call pass, live captions, storage, export
  SorokaText             filler removal, insertion formatting
  SorokaInput            Fn monitor, text insertion (AX → pasteboard), caret locator
  SorokaRouter           routing.json (task × language × condition → model), ModelRouter, power/thermal/memory monitor
  SorokaBench            soroka-bench CLI
Tools/convert/<model>/   Python exporters to .aimodel (coreai-torch / coreai-opt) + parity checks + RESULTS.md
Bench/                   manifests, scripts (fetch, score, summarize, gates), results (gitignored)
```

## Build & run

```sh
xcodegen generate
xcodebuild -project Soroka.xcodeproj -scheme Soroka build       # app
(cd Packages/SorokaKit && swift test && swift build -c release) # package + soroka-bench
zsh Tools/install_dev_models.sh                                 # link converted models for the app
```

Models are produced by `Tools/convert/*` (see each `RESULTS.md`); large files are not in git.
