import Foundation

/// soroka-bench — runs the app's own pipelines on datasets and writes raw results for scoring.
///
///   soroka-bench asr --manifest Bench/manifests/x.jsonl --model path/to/model.mlmodelc [--compute ane|gpu|cpu] --out dir
///   soroka-bench perf-dictation --manifest … --model … [--repeat 20] [--warmup 3] --out dir
///   soroka-bench model-load --model … [--repeat 10] --out dir
///   soroka-bench runner-load --model x.mlmodelc --compute ane|cpu [--only f1,f2]
///       one `CoreMLRunner` load: per-function compile/load times, the Core ML cache size; run under a fresh binary
///       name for a cold cache (`--cpu-bridge <ms>` the app's bridge, `--leftovers 1` its launch cleanup first,
///       `--linger <s>` ≥ 30 to see the bridge's CPU programs removed; `SOROKA_KEEP_CPU_BRIDGE_CACHE=1` keeps them)
///   --manifest dev (asr, perf-dictation, asr-stream, call-vad): the dataset the Debug app captured on this Mac
///       (~/Library/Application Support/Soroka-Dev/dataset/dictation/*/manifest.jsonl); a directory works too
/// Every suite runs the models on Core ML (`.mlmodelc`), as the app does. Core AI, its A/B suites (`runtime-parity`,
/// `step-profile --ab`, `leak`) and the Core AI-only reference models (Whisper, pyannote, LS-EEND, GigaAM CTC) were
/// removed in 0.2.5 (Bench/README.md).
let args = Arguments(CommandLine.arguments)

await run(args)

func run(_ args: Arguments) async {
    do {
        switch args.command {
        case "asr": try await ASRSuite.run(args)
        case "perf-dictation": try await DictationPerfSuite.run(args)
        case "model-load": try await ModelLoadSuite.run(args)
        case "runner-load": try await RunnerLoadSuite.run(args)
        case "asr-stream": try await StreamSuite.run(args)
        case "calls": CallsSuite.run(args)
        case "call-watch": try await CallWatchSuite.run(args)
        case "call-sim": try await CallSimSuite.run(args)
        case "diarize": try await DiarizeSuite.run(args)
        case "live-diarize": try await LiveDiarizeSuite.run(args)
        case "search": try SearchSuite.run(args)
        case "calls-list": try CallsListSuite.run(args)
        case "call-vad": try await CallVADSuite.run(args)
        case "mic-start": try await MicStartSuite.run(args)
        case "lid": try await LIDSuite.run(args)
        case "call-mix": try await CallMixSuite.run(args)
        case "step-profile": try await StepProfileSuite.run(args)
        default:
            print("usage: soroka-bench <asr|perf-dictation|model-load> [options]  (see Bench/README.md)")
        }
    } catch {
        FileHandle.standardError.write(Data("error: \(String(reflecting: error))\n".utf8))
        exit(1)
    }
}
