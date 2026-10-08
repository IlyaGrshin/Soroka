import CoreAI
import Darwin
import Foundation

/// Memory growth per Core AI call, with runtime-allocated outputs vs preallocated `outputViews`.
/// Uses Silero VAD's explicit-state asset (inputs `audio` [1,576], `state_in` [2,1,128]; outputs `prob`, `state_out`).
/// Calls are capped (default 3000) because runtime-allocated outputs leak IOSurfaces and abort the process at ~10k.
///
///   soroka-bench leak --model Tools/convert/silero_vad/out/silero_vad_v6_fp32_explicit.aimodel --compute ane --calls 3000
@available(macOS 27, *)
enum LeakSuite {
    static func run(_ args: Arguments) async throws {
        let url = URL(filePath: try args.require("model"))
        let calls = min(args.int("calls", default: 3000), 5000)
        let options = EngineFactory.computeUnit(args.string("compute"))
            .map { SpecializationOptions(preferredComputeUnitKind: $0.coreAI) } ?? .default
        let model = try await AIModel.specialize(contentsOf: url, options: options)
        guard let function = try model.loadFunction(named: "main") else { return }

        let inputs: [String: NDArray] = [
            "audio": NDArray(scalars: [Float](repeating: 0.01, count: 576), shape: [1, 576]),
            "state_in": NDArray(scalars: [Float](repeating: 0, count: 256), shape: [2, 1, 128]),
        ]
        for mode in ["runtime-alloc", "preallocated"] {
            let before = footprint()
            let start = ContinuousClock.now
            var prob = NDArray(shape: [1, 1], scalarType: .float32)
            var state = NDArray(shape: [2, 1, 128], scalarType: .float32)
            for _ in 0..<calls {
                if mode == "preallocated" {
                    var views = InferenceFunction.MutableViews()
                    views.insert(&prob, for: "prob")
                    views.insert(&state, for: "state_out")
                    _ = try await function.run(inputs: inputs, outputViews: views)
                } else {
                    _ = try await function.run(inputs: inputs)
                }
            }
            let elapsed = ContinuousClock.now - start
            let growth = Double(footprint() - before) / Double(calls)
            print(String(format: "%-14@ calls=%d  growth=%.2f KB/call  mean=%.1f µs/call", mode as NSString, calls,
                         growth / 1024, Double(elapsed.components.attoseconds) / 1e12 / Double(calls)
                             + Double(elapsed.components.seconds) * 1e6 / Double(calls)))
        }
    }

    /// Physical footprint (what Activity Monitor shows as Memory), includes IOSurface-backed allocations.
    static func footprint() -> Int64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Int64(info.phys_footprint) : 0
    }
}
