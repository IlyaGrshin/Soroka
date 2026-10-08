// Probe: Core ML load time, MLComputePlan placement per op and warm latency from Swift (generic over the model IO).
//   swiftc -O bench.swift -o out/bench && INPUT_features=out/in_5s_features.f16 INPUT_length=out/in_5s_length.i32 out/bench <model.mlmodelc> <cpu|ne|gpu|all> [calls] [--ops] [--function encoder_5s]
// Inputs: every multi-array input is filled from $INPUT_<name> (raw little-endian bytes of the input dtype) when set,
// otherwise with deterministic values in [-1, 1) (latency does not depend on the values). Outputs are preallocated
// (outputBackings), like CoreAIRunner does for ANE. Prints one JSON line. One model per process; the caller adds the
// timeout watchdog (the first ANE load compiles).
import CoreML
import Foundation

let args = CommandLine.arguments
let url = URL(fileURLWithPath: args[1])
let unitName = args.count > 2 ? args[2] : "ne"
let calls = args.count > 3 ? Int(args[3])! : 200
let listOps = args.contains("--ops")
let function = args.firstIndex(of: "--function").map { args[$0 + 1] }
let units: [String: MLComputeUnits] = ["cpu": .cpuOnly, "ne": .cpuAndNeuralEngine, "gpu": .cpuAndGPU, "all": .all]

func json(_ v: Any) -> String {
    String(decoding: try! JSONSerialization.data(withJSONObject: v, options: [.sortedKeys]), as: UTF8.self)
}

let cfg = MLModelConfiguration()
cfg.computeUnits = units[unitName]!
if let function { cfg.functionName = function }
var la = [Double](repeating: 0, count: 3)
getloadavg(&la, 3)

var t0 = Date()
let model = try MLModel(contentsOf: url, configuration: cfg)
let loadMs = Date().timeIntervalSince(t0) * 1000
t0 = Date()
_ = try MLModel(contentsOf: url, configuration: cfg)
let reloadMs = Date().timeIntervalSince(t0) * 1000

// Placement per op (MLComputePlan, macOS 14.4+): preferred device + whether the ANE supports the op + cost share.
t0 = Date()
let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
let planMs = Date().timeIntervalSince(t0) * 1000
var placed: [String: Int] = [:], costBy: [String: Double] = [:], aneSupported = 0, total = 0
var notANE: [String: Int] = [:]
func devName(_ d: MLComputeDevice?) -> String {
    switch d {
    case .cpu?: return "CPU"
    case .gpu?: return "GPU"
    case .neuralEngine?: return "ANE"
    default: return "-"
    }
}
if case .program(let prog) = plan.modelStructure {
    for (name, fn) in prog.functions where function == nil || name == function {
        func walk(_ block: MLModelStructure.Program.Block) {
            for op in block.operations {
                for b in op.blocks { walk(b) }
                if op.operatorName == "const" { continue }
                total += 1
                let usage = plan.deviceUsage(for: op)
                let dev = devName(usage?.preferred)
                placed[dev, default: 0] += 1
                costBy[dev, default: 0] += plan.estimatedCost(of: op)?.weight ?? 0
                if let u = usage, u.supported.contains(where: { if case .neuralEngine = $0 { true } else { false } }) {
                    aneSupported += 1
                }
                if dev != "ANE" { notANE["\(op.operatorName)@\(dev)", default: 0] += 1 }
                if listOps { print("  \(dev) \(op.operatorName) \(op.outputs.map(\.name).joined(separator: ","))") }
            }
        }
        walk(fn.block)
    }
}

func makeArray(_ c: MLMultiArrayConstraint, env: String?) throws -> MLMultiArray {
    let a = try MLMultiArray(shape: c.shape, dataType: c.dataType)
    let n = a.count
    a.withUnsafeMutableBytes { p, _ in
        let bytes = p.count
        if let path = env, let d = FileManager.default.contents(atPath: path) {
            precondition(d.count >= bytes, "\(path): \(d.count) < \(bytes) bytes")
            d.withUnsafeBytes { p.copyMemory(from: UnsafeRawBufferPointer(rebasing: $0[0..<bytes])) }
            return
        }
        var s: UInt32 = 12345
        func next() -> Float { s = s &* 1_664_525 &+ 1_013_904_223; return Float(s >> 8) / Float(1 << 24) * 2 - 1 }
        switch c.dataType {
        case .float16: let b = p.bindMemory(to: Float16.self); for i in 0..<n { b[i] = Float16(next()) }
        case .float32: let b = p.bindMemory(to: Float.self); for i in 0..<n { b[i] = next() }
        case .int32: let b = p.bindMemory(to: Int32.self); for i in 0..<n { b[i] = 1 }
        default: break
        }
    }
    return a
}

var feeds: [String: MLFeatureValue] = [:]
for (name, d) in model.modelDescription.inputDescriptionsByName {
    let c = d.multiArrayConstraint!
    feeds[name] = MLFeatureValue(multiArray: try makeArray(c, env: ProcessInfo.processInfo.environment["INPUT_\(name)"]))
}
let input = try MLDictionaryFeatureProvider(dictionary: feeds)
let opts = MLPredictionOptions()
var backings: [String: Any] = [:]
for (name, d) in model.modelDescription.outputDescriptionsByName {
    if let c = d.multiArrayConstraint { backings[name] = try MLMultiArray(shape: c.shape, dataType: c.dataType) }
}
opts.outputBackings = backings

t0 = Date()
_ = try model.prediction(from: input, options: opts)
let firstMs = Date().timeIntervalSince(t0) * 1000
for _ in 0..<20 { _ = try model.prediction(from: input, options: opts) }
var times = [Double]()
for _ in 0..<calls {
    let s = DispatchTime.now().uptimeNanoseconds
    _ = try model.prediction(from: input, options: opts)
    times.append(Double(DispatchTime.now().uptimeNanoseconds - s) / 1e6)
}
times.sort()
var la2 = [Double](repeating: 0, count: 3)
getloadavg(&la2, 3)
let r3 = { (x: Double) in (x * 1000).rounded() / 1000 }
print(json([
    "model": url.lastPathComponent, "function": function ?? "main", "unit": unitName, "load_ms": r3(loadMs), "reload_ms": r3(reloadMs),
    "plan_ms": r3(planMs), "first_call_ms": r3(firstMs),
    "median_ms": r3(times[times.count / 2]), "p95_ms": r3(times[times.count * 95 / 100]), "calls": calls,
    "ops": total, "placed": placed, "ane_supported": aneSupported,
    "cost_share": costBy.mapValues { r3($0) }, "not_ane": notANE,
    "loadavg": [la[0], la2[0]].map { (($0 * 100).rounded()) / 100 },
]))
