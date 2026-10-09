import CoreAI
import Foundation
import SorokaInference
import SorokaReference
import SorokaText

/// Builds an engine from `--engine` / `--model` / `--compute` options.
enum EngineFactory {
    static func make(_ args: Arguments) throws -> any ASREngine {
        let name = args.string("engine", default: "gigaam")
        switch name {
        case "gigaam":
            let model = URL(filePath: try args.require("model"))
            let quant = args.string("quant") ?? quantization(from: model.lastPathComponent)
            let engine = try GigaAMEngine(modelURL: model, quantization: quant, stride: args.int("stride", default: 4),
                                          computeUnit: computeUnit(args.string("compute")))
            engine.expectFrequentReshapes = args.flag("reshapes")
            return engine
        case "parakeet":
            let model = URL(filePath: try args.require("model"))
            let engine = try ParakeetEngine(modelURL: model, quantization: args.string("quant") ?? quantization(from: model.lastPathComponent),
                                            encoderUnit: computeUnit(args.string("compute")) ?? .neuralEngine)
            // Benchmarks measure the ANE: no CPU bridge unless asked (--cpu-bridge <ms>).
            engine.cpuBridgeAfter = args.string("cpu-bridge").flatMap(Int.init).map { .milliseconds($0) }
            return engine
        case "gigaam-rnnt":
            // --step-dir <dir with rnnt_step_weights.f16 / vocab_scores.json>  --rnnt-decode coreai|hybrid|swift
            // --joint-block 8  --tie-margin 0.25  --bias <phrases.txt, one per line>  --bias-weight 3 --bias-slack 2 --bias-over-blank 1
            // --vocab builtin|bias|replace (built-in design/development vocabulary)  --builtin-weight 1.25
            let engine = try GigaAMRNNTEngine(directory: URL(filePath: try args.require("model")),
                                              encoderUnit: computeUnit(args.string("compute")) ?? .neuralEngine,
                                              stepDirectory: args.string("step-dir").map { URL(filePath: $0) })
            if let mode = args.string("rnnt-decode") {
                guard let m = GigaAMRNNTEngine.DecodeMode(rawValue: mode) else { throw BenchError.unknownEngine("rnnt-decode \(mode)") }
                engine.decodeMode = m
            }
            // Benchmarks measure the ANE: no CPU bridge unless asked (--cpu-bridge <ms>).
            engine.cpuBridgeAfter = args.string("cpu-bridge").flatMap(Int.init).map { .milliseconds($0) }
            engine.jointBlock = args.int("joint-block", default: engine.jointBlock)
            engine.tieMargin = Float(args.double("tie-margin", default: Double(engine.tieMargin)))
            engine.inflectionSlack = args.int("bias-slack", default: engine.inflectionSlack)
            if let v = args.string("bias-over-blank") { engine.biasOverBlank = v != "0" }
            // --vocab builtin|bias: the built-in design/development vocabulary's phrases (with or instead of --bias),
            // at --builtin-weight (default `GigaAMRNNTEngine.builtinBiasWeight`), as the app does.
            let builtin = ["builtin", "bias"].contains(args.string("vocab") ?? "") ? BuiltinVocabulary.biasPhrases() : []
            if args.string("bias") != nil || !builtin.isEmpty {
                let own = try (args.string("bias").map { try String(contentsOf: URL(filePath: $0), encoding: .utf8) } ?? "")
                    .split(whereSeparator: \.isNewline).map(String.init).filter { !$0.hasPrefix("#") }
                let failed = engine.setBiasPhrases([
                    (own, Float(args.double("bias-weight", default: Double(GigaAMRNNTEngine.defaultBiasWeight)))),
                    (builtin, Float(args.double("builtin-weight", default: Double(GigaAMRNNTEngine.builtinBiasWeight)))),
                ])
                print("bias: \(engine.biasPhraseCount) token sequences from \(own.count + builtin.count) phrases"
                      + (failed.isEmpty ? "" : "; not tokenizable: \(failed)"))
            }
            print("rnnt decode: \(engine.decodeMode.rawValue)")
            return engine
        case "whisper":
            guard #available(macOS 27, *) else { throw ModelRuntime.unavailable() }
            return try WhisperEngine(encoderURL: URL(filePath: try args.require("model")),
                                     encoderUnit: (computeUnit(args.string("compute")) ?? .cpu).coreAI)
        case "apple":
            return SpeechTranscriberEngine(language: args.string("lang") == "ru" ? .ru : .en)
        case "apple-dictation":
            return SpeechTranscriberEngine(language: args.string("lang") == "en" ? .en : .ru, kind: .dictation)
        default:
            throw BenchError.unknownEngine(name)
        }
    }

    static func computeUnit(_ name: String?) -> ComputeUnit? {
        switch name {
        case "ane": .neuralEngine
        case "gpu": .gpu
        case "cpu": .cpu
        default: nil
        }
    }

    static func quantization(from filename: String) -> String {
        for q in ["fp16_ane", "pal6c", "pal6", "pal4", "int4", "int8", "fp4", "fp8", "fp16", "fp32"] where filename.contains(q) { return q }
        return "unknown"
    }
}
