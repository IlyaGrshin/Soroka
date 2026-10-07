// Probe: Core ML Silero VAD per-window latency from Swift + compute-plan device placement.
//   swiftc -O bench.swift -o out/bench && out/bench out/silero_vad_v6_fp32.mlmodelc [calls]
// Preallocated inputs, outputBackings (no per-call output allocation), state fed back by memcpy.
import CoreML
import Foundation

let args = CommandLine.arguments
let url = URL(fileURLWithPath: args[1])
let calls = args.count > 2 ? Int(args[2])! : 5000
let synth = URL(fileURLWithPath: "out/cache/synth_windows.npy")

func loadWindows() throws -> [[Float]] {  // minimal .npy reader: float32 [N, 576] (cast in Python if needed)
    let d = try Data(contentsOf: synth)
    let hlen = Int(d[8]) | Int(d[9]) << 8
    let header = String(decoding: d[10..<(10 + hlen)], as: UTF8.self)
    precondition(header.contains("<f4"), header)
    let body = d[(10 + hlen)...]
    let floats = body.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    return stride(from: 0, to: min(floats.count, 576 * 200), by: 576).map { Array(floats[$0..<($0 + 576)]) }
}

let names: [(MLComputeUnits, String)] = [(.cpuOnly, "cpuOnly"), (.cpuAndNeuralEngine, "cpuAndNE"),
                                         (.cpuAndGPU, "cpuAndGPU"), (.all, "all")]
let wins = try loadWindows()
print("model \(url.lastPathComponent), \(calls) calls, load avg: ", terminator: "")
var la = [Double](repeating: 0, count: 3); getloadavg(&la, 3); print(la.map { String(format: "%.2f", $0) })

for (unit, name) in names {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = unit
    let t0 = Date()
    let model = try MLModel(contentsOf: url, configuration: cfg)
    let loadMs = Date().timeIntervalSince(t0) * 1000

    // Device placement per op (MLComputePlan, macOS 14.4+).
    let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
    var placement: [String: Int] = [:]
    if case .program(let prog) = plan.modelStructure, let main = prog.functions["main"] {
        for op in main.block.operations where op.operatorName != "const" {
            let dev = plan.deviceUsage(for: op)?.preferred
            let key: String
            switch dev {
            case .cpu?: key = "CPU"
            case .gpu?: key = "GPU"
            case .neuralEngine?: key = "ANE"
            default: key = "-"
            }
            placement[key, default: 0] += 1
            if let u = plan.deviceUsage(for: op), u.supported.contains(where: {
                if case .neuralEngine = $0 { return true } else { return false } }) {
                placement["aneSupported", default: 0] += 1
            } else if unit == .cpuAndNeuralEngine, ProcessInfo.processInfo.environment["VERBOSE"] != nil {
                print("  not ANE-supported: \(op.operatorName)")
            }
        }
    }

    let audio = try MLMultiArray(shape: [1, 576], dataType: .float32)
    let stateIn = try MLMultiArray(shape: [2, 1, 128], dataType: .float32)
    let prob = try MLMultiArray(shape: [1, 1], dataType: .float32)
    let stateOut = try MLMultiArray(shape: [2, 1, 128], dataType: .float32)
    let input = try MLDictionaryFeatureProvider(dictionary: ["audio": audio, "state_in": stateIn])
    let opts = MLPredictionOptions()
    opts.outputBackings = ["prob": prob, "state_out": stateOut]
    func step(_ w: [Float]) throws {
        w.withUnsafeBufferPointer { src in
            audio.withUnsafeMutableBytes { p, _ in p.copyMemory(from: UnsafeRawBufferPointer(src)) }
        }
        let out = try model.prediction(from: input, options: opts)
        let so = out.featureValue(for: "state_out")!.multiArrayValue!
        so.withUnsafeBytes { s in stateIn.withUnsafeMutableBytes { d, _ in d.copyMemory(from: s) } }
    }
    for i in 0..<100 { try step(wins[i % wins.count]) }
    var times = [Double](); times.reserveCapacity(calls)
    for i in 0..<calls {
        let s = DispatchTime.now().uptimeNanoseconds
        try step(wins[i % wins.count])
        times.append(Double(DispatchTime.now().uptimeNanoseconds - s) / 1000)
    }
    times.sort()
    let med = times[times.count / 2], p95 = times[times.count * 95 / 100]
    print(String(format: "%-10@ load %5.0f ms | median %6.1f us  p95 %6.1f us | ops %@", name, loadMs, med, p95,
                 placement.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: " ")))
}
