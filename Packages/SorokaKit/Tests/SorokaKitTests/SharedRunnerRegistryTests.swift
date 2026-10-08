import Foundation
import Synchronization
import Testing
@testable import SorokaInference

@Suite struct SharedRunnerRegistryTests {
    final class Runner: Sendable {
        let generation: Int
        init(_ generation: Int) { self.generation = generation }
    }

    static let key = SharedRunnerKey(path: "/m/x.aimodel", functionName: "main", computeUnit: "default", reshapes: false,
                                     only: [], cpuBridgeAfter: "")

    /// One load per key while a holder keeps the runner; after `removeAll` (pack files replaced) the next request
    /// loads anew, and the old holder keeps its runner.
    @Test func removeAllMakesTheNextRequestLoadAgain() async throws {
        let registry = SharedRunnerRegistry<Runner>()
        let loads = Mutex(0)
        let load: @Sendable () async throws -> Runner = { Runner(loads.withLock { $0 += 1; return $0 }) }
        let first = try await registry.runner(for: Self.key, load: load)
        let again = try await registry.runner(for: Self.key, load: load)
        #expect(first === again && loads.withLock { $0 } == 1)
        registry.removeAll()
        let fresh = try await registry.runner(for: Self.key, load: load)
        #expect(fresh !== first && fresh.generation == 2 && first.generation == 1)
    }
}
