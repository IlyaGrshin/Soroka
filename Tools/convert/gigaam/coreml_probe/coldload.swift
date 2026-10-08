// Cold first load of a Core ML model (ANE compile) per function, as an app would do on first launch.
//   swiftc -O coldload.swift -o out/coldload
//   python3 coldload.py <model.mlmodelc> [functions…]     # copies the binary under a fresh name = empty cache
// Core ML caches the specialized program per process name (bundle ID for apps) and OS build:
//   ~/Library/Caches/<process name>/com.apple.e5rt.e5bundlecache/<build>/<model hash>/<config hash>.bundle/H16G.bundle
// so a binary under a new name has an empty cache (like Core AI's «runner-load под новым именем бинаря»).
// Loads every function one after another (one ANE compile at a time), then once more (warm), then one prediction per
// function. Prints one JSON line.
import CoreML
import Foundation

let args = CommandLine.arguments
let url = URL(fileURLWithPath: args[1])
let unit: MLComputeUnits = args[2] == "cpu" ? .cpuOnly : args[2] == "all" ? .all : .cpuAndNeuralEngine
let functions: [String?] = args.count > 3 ? args[3].split(separator: ",").map { String($0) } : [nil]

func load(_ fn: String?) throws -> (MLModel, Double) {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = unit
    if let fn { cfg.functionName = fn }
    let t0 = DispatchTime.now().uptimeNanoseconds
    let m = try MLModel(contentsOf: url, configuration: cfg)
    return (m, Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
}

var cold: [String: Double] = [:], warm: [String: Double] = [:], first: [String: Double] = [:]
var models: [String: MLModel] = [:]
let t0 = DispatchTime.now().uptimeNanoseconds
for fn in functions {
    let (m, ms) = try load(fn)
    cold[fn ?? "main"] = (ms * 10).rounded() / 10
    models[fn ?? "main"] = m
}
let total = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
for fn in functions { warm[fn ?? "main"] = ((try load(fn).1) * 10).rounded() / 10 }
for (name, m) in models {
    var feeds: [String: MLFeatureValue] = [:]
    for (k, d) in m.modelDescription.inputDescriptionsByName {
        let c = d.multiArrayConstraint!
        let a = try MLMultiArray(shape: c.shape, dataType: c.dataType)
        a.withUnsafeMutableBytes { p, _ in memset(p.baseAddress!, 0, p.count) }
        if c.dataType == .int32 || c.shape.count == 1 {  // lengths / tokens: a valid value
            a[0] = NSNumber(value: c.shape.count == 1 ? 37 : 1)
        }
        feeds[k] = MLFeatureValue(multiArray: a)
    }
    let s = DispatchTime.now().uptimeNanoseconds
    _ = try m.prediction(from: MLDictionaryFeatureProvider(dictionary: feeds))
    first[name] = (Double(DispatchTime.now().uptimeNanoseconds - s) / 1e5).rounded() / 10
}
var la = [Double](repeating: 0, count: 3)
getloadavg(&la, 3)
let out: [String: Any] = ["model": url.lastPathComponent, "process": ProcessInfo.processInfo.processName,
                          "cold_ms": cold, "cold_total_ms": (total * 10).rounded() / 10, "warm_ms": warm,
                          "first_call_ms": first, "loadavg": (la[0] * 100).rounded() / 100]
print(String(decoding: try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys]), as: UTF8.self))
