import CoreAI
import Foundation
import SorokaInference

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
            return try ParakeetEngine(modelURL: model, quantization: args.string("quant") ?? quantization(from: model.lastPathComponent),
                                      encoderUnit: computeUnit(args.string("compute")) ?? .neuralEngine)
        case "gigaam-rnnt":
            return try GigaAMRNNTEngine(directory: URL(filePath: try args.require("model")),
                                        encoderUnit: computeUnit(args.string("compute")) ?? .neuralEngine)
        case "whisper":
            return try WhisperEngine(encoderURL: URL(filePath: try args.require("model")),
                                     encoderUnit: computeUnit(args.string("compute")) ?? .cpu)
        case "apple":
            return SpeechTranscriberEngine(language: args.string("lang") == "ru" ? .ru : .en)
        case "apple-dictation":
            return SpeechTranscriberEngine(language: args.string("lang") == "en" ? .en : .ru, kind: .dictation)
        default:
            throw BenchError.unknownEngine(name)
        }
    }

    static func computeUnit(_ name: String?) -> ComputeUnitKind? {
        switch name {
        case "ane": .neuralEngine
        case "gpu": .gpu
        case "cpu": .cpu
        default: nil
        }
    }

    static func quantization(from filename: String) -> String {
        for q in ["fp16_ane", "pal4", "int4", "int8", "fp4", "fp8", "fp16", "fp32"] where filename.contains(q) { return q }
        return "unknown"
    }
}
