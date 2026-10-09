import Foundation
import SorokaCore

/// soroka-bench — runs the app's own pipelines on datasets and writes raw results for scoring.
///
///   soroka-bench asr --manifest Bench/manifests/x.jsonl --model path/to/model.aimodel [--compute ane|gpu|cpu] --out dir
///   soroka-bench perf-dictation --manifest … --model … [--repeat 20] [--warmup 3] --out dir
///   soroka-bench model-load --model … [--repeat 10] --out dir
///   soroka-bench runner-load --model x.aimodel --compute ane|cpu [--only f1,f2] [--prewarm 1]
///       one CoreAIRunner load: source (aot/aotCache/cache/jit) + ms; run under a fresh binary name for a cold cache
///       (a `.mlmodelc` loads through CoreMLRunner: per-function compile/load times; prints the Core ML cache size;
///       `--cpu-bridge <ms>` the app's bridge, `--leftovers 1` its launch cleanup first, `--linger <s>` ≥ 30 to see
///       the bridge's CPU programs removed; `SOROKA_KEEP_CPU_BRIDGE_CACHE=1` keeps them)
///   soroka-bench runtime-parity --model <gigaam dir with .aimodel + .mlmodelc> --step-dir … --manifest …
///       GigaAM e2e_rnnt on Core ML vs Core AI in one process: encoder parity, transcripts, latency per bucket
///   Runtime as in the app: Core ML (`.mlmodelc` siblings of the Core AI assets; an asset with only its `.aimodel`
///   loads on Core AI). SOROKA_RUNTIME=coreai forces Core AI (macOS 27), SOROKA_RUNTIME=coreml strict Core ML
///   --manifest dev (asr, perf-dictation, asr-stream, call-vad): the dataset the Debug app captured on this Mac
///       (~/Library/Application Support/Soroka-Dev/dataset/dictation/*/manifest.jsonl); a directory works too
let args = Arguments(CommandLine.arguments)

// Every suite runs the app's models on Core ML, as the app does (Core AI with SOROKA_RUNTIME=coreai on macOS 27).
// Reference models (Whisper, pyannote, LS-EEND), `leak` and `runtime-parity` need Core AI (macOS 27) and say so.
await run(args)

/// Error of a suite that needs Core AI, on macOS 26.
func needsCoreAI(_ suite: String) -> Error { SorokaError.unsupported("soroka-bench \(suite) needs macOS 27 (Core AI)") }

func run(_ args: Arguments) async {
    do {
        switch args.command {
        case "asr": try await ASRSuite.run(args)
        case "perf-dictation": try await DictationPerfSuite.run(args)
        case "model-load": try await ModelLoadSuite.run(args)
        case "runner-load": try await RunnerLoadSuite.run(args)
        case "runtime-parity":
            guard #available(macOS 27, *) else { throw needsCoreAI("runtime-parity") }
            try await RuntimeParitySuite.run(args)
        case "leak":
            guard #available(macOS 27, *) else { throw needsCoreAI("leak") }
            try await LeakSuite.run(args)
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
