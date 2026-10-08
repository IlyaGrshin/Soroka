import Foundation
import SorokaCore
import SorokaInference

extension RunnerLoadSuite {
    /// `CoreMLRunner`: each function loaded alone first (compile time per function; one ANE compile at a time), then
    /// the runner as the app creates it (`--cpu-bridge <ms>`), and the bridge handover.
    static func coreML(url: URL, unit: ComputeUnit?, only: Set<String>?, args: Arguments) async throws {
        print("Core ML · process:", ProcessInfo.processInfo.processName)
        print("Core ML cache at start:", CoreMLRunner.programCacheMegabytes, "MB")
        if args.int("leftovers", default: 0) == 1 { // --leftovers 1: the app's launch cleanup first
            let freed = await CoreMLRunner.removeCPUBridgeLeftovers(models: [url])
            print("launch cleanup: freed \(freed / 1_000_000) MB, cache now \(CoreMLRunner.programCacheMegabytes) MB")
        }
        let names = try await CoreMLRunner.functionNames(url: url, only: only)
        for name in names where args.int("per-function", default: 1) == 1 { // --per-function 0: only the runner (bridge test)
            let start = Timestamp.now()
            _ = try await CoreMLRunner(url: url, computeUnit: unit, only: [name])
            print(String(format: "  %@: %.1f ms", name, start.milliseconds(to: .now())))
        }
        let start = Timestamp.now()
        let bridge = args.string("cpu-bridge").flatMap(Int.init).map { Duration.milliseconds($0) }
        let runner = try await CoreMLRunner(url: url, computeUnit: unit, only: only, cpuBridgeAfter: bridge)
        print(String(format: "runner: %@ in %.1f ms, functions %@, on CPU bridge: %@", runner.loadSource.rawValue,
                     runner.loadMilliseconds, runner.functionNames.joined(separator: ","), runner.isBridgedOnCPU ? "yes" : "no"))
        // One call of the first function now (bridged: its CPU model, loaded on first use) and after the handover.
        let first = names[0]
        let shapes = runner.inputNames.compactMap { name in runner.inputShape(name).map { (name, $0) } }
        let inputs = Dictionary(uniqueKeysWithValues: shapes.map { name, shape in
            (name, (values: [Float](repeating: shape.reduce(1, *) == 1 ? 100 : 0.1, count: shape.reduce(1, *)), shape: shape))
        })
        func call(_ label: String) async throws {
            let t0 = Timestamp.now()
            _ = try await runner.run(inputs: inputs, output: runner.outputNames[0], function: first)
            print(String(format: "%@ call (%@): %.1f ms, at %.1f ms", first, label, t0.milliseconds(to: .now()), start.milliseconds(to: .now())))
        }
        if shapes.count == runner.inputNames.count { try await call(runner.isBridgedOnCPU ? "CPU bridge" : "ANE") }
        while runner.isBridgedOnCPU { try await Task.sleep(for: .milliseconds(100)) }
        print(String(format: "on ANE after %.1f ms, Core ML cache %d MB", start.milliseconds(to: .now()), CoreMLRunner.programCacheMegabytes))
        if shapes.count == runner.inputNames.count { try await call("ANE") }
        // --linger <s>: stay alive so Core ML finishes writing its cache (`~/Library/Caches/<process>/com.apple.e5rt…`
        // is written in the background after a load; a process that exits at once leaves it incomplete).
        // The bridge's CPU programs are removed 15 s after the handover: linger ≥ 30 s to see it.
        if let linger = args.string("linger").flatMap(Int.init) { try await Task.sleep(for: .seconds(linger)) }
        print("Core ML cache at exit:", CoreMLRunner.programCacheMegabytes, "MB")
    }
}
