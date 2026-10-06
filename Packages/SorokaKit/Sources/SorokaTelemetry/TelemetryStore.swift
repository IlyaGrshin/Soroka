import Foundation
import os
import SorokaMetrics
import Synchronization

private let telemetryLog = Logger(subsystem: "com.grshn.soroka", category: "telemetry")

/// The pending report on disk (`telemetry.json`, a few KB of numbers) and the once-a-day send.
///
/// - Nothing is collected or kept without consent: `collect` / `recordLoad` ignore values when `consented` is false,
///   and `revokeConsent()` deletes the file and everything in memory.
/// - A report is due when its period is ≥ `interval` old and the last one went out ≥ `interval` ago. A failed send is
///   retried with a growing pause (`retryBase` × 2ⁿ, at most `retryMax`); data older than `maxAge` is dropped, not
///   queued forever. Sending never blocks recording: the period is taken out under the lock, and merged back if the
///   send fails.
public final class TelemetryStore: Sendable {
    public struct Policy: Sendable {
        public var interval: TimeInterval = 86_400
        public var maxAge: TimeInterval = 7 * 86_400
        public var retryBase: TimeInterval = 300
        public var retryMax: TimeInterval = 6 * 3600

        public init() {}
    }

    public enum Outcome: Sendable, Equatable {
        case notConsented, notDue, nothingToSend, busy
        case sent
        /// The period is older than `maxAge` (or the server refused it): deleted unsent.
        case dropped
        case retryAt(Date)
    }

    struct Persisted: Codable, Equatable {
        var version = 1
        var aggregate = TelemetryAggregate()
        var lastSent: Date?
        var failures = 0
        var nextAttempt: Date?
        /// What was sent last time (Settings → «Что отправляется»).
        var lastPayload: TelemetryPayload?
    }

    private struct State {
        var persisted: Persisted
        var sending = false
        /// Bumped by `revokeConsent`: a send in flight then neither restores nor saves anything.
        var generation = 0
    }

    public let fileURL: URL
    public let policy: Policy
    private let transport: any TelemetryTransport
    private let state: Mutex<State>

    public init(fileURL: URL, transport: any TelemetryTransport, policy: Policy = Policy()) {
        self.fileURL = fileURL
        self.transport = transport
        self.policy = policy
        let loaded = (try? Data(contentsOf: fileURL)).flatMap { try? Self.decoder.decode(Persisted.self, from: $0) }
        state = Mutex(State(persisted: loaded ?? Persisted()))
    }

    // MARK: Collecting

    /// Merges a drained `PerfRecorder` period (ignored without consent).
    public func collect(_ drained: [String: LatencyHistogram], consented: Bool, now: Date = Date()) {
        guard consented, !drained.isEmpty else { return }
        state.withLock { s in
            s.persisted.aggregate.merge(drained, now: now)
            save(s.persisted)
        }
    }

    /// A finished model load (ignored without consent).
    public func recordLoad(asset: String, unit: String, source: String, bridged: Bool, milliseconds: Double,
                           consented: Bool, now: Date = Date()) {
        guard consented else { return }
        state.withLock { s in
            s.persisted.aggregate.recordLoad(asset: asset, unit: unit, source: source, bridged: bridged,
                                             milliseconds: milliseconds, now: now)
            save(s.persisted)
        }
    }

    /// Consent withdrawn: the pending period, the last report and the file are deleted.
    public func revokeConsent() {
        state.withLock { s in
            s.persisted = Persisted()
            s.generation += 1
            try? FileManager.default.removeItem(at: fileURL)
        }
    }

    // MARK: Reading

    /// The report the pending period would make now (nil if nothing was collected yet).
    public func pendingPayload(environment: TelemetryEnvironment, now: Date = Date()) -> TelemetryPayload? {
        state.withLock { s in
            s.persisted.aggregate.isEmpty ? nil : s.persisted.aggregate.payload(environment: environment, now: now)
        }
    }

    public var lastPayload: TelemetryPayload? { state.withLock { $0.persisted.lastPayload } }
    public var lastSent: Date? { state.withLock { $0.persisted.lastSent } }

    // MARK: Sending

    /// Sends the pending period if it is due (`force`: now, e.g. the Debug «Отправить сейчас»).
    @discardableResult
    public func sendIfDue(environment: TelemetryEnvironment, consented: Bool, force: Bool = false,
                          now: Date = Date()) async -> Outcome {
        guard consented else { return .notConsented }
        let policy = policy
        let taken = state.withLock { s -> (Outcome?, TelemetryAggregate, Int) in
            guard !s.sending else { return (.busy, .init(), 0) }
            let p = s.persisted
            if let start = p.aggregate.periodStart, now.timeIntervalSince(start) > policy.maxAge {
                s.persisted.aggregate = TelemetryAggregate()
                s.persisted.failures = 0
                s.persisted.nextAttempt = nil
                save(s.persisted)
                return (.dropped, .init(), 0)
            }
            guard let start = p.aggregate.periodStart, !p.aggregate.isEmpty else { return (.nothingToSend, .init(), 0) }
            if !force {
                let periodDone = now.timeIntervalSince(start) >= policy.interval
                let spaced = p.lastSent.map { now.timeIntervalSince($0) >= policy.interval } ?? true
                let retryReady = p.nextAttempt.map { now >= $0 } ?? true
                guard periodDone, spaced, retryReady else { return (.notDue, .init(), 0) }
            }
            s.sending = true
            s.persisted.aggregate = TelemetryAggregate()
            save(s.persisted)
            return (nil, p.aggregate, s.generation)
        }
        if let outcome = taken.0 { return outcome }
        let (_, aggregate, generation) = taken
        let payload = aggregate.payload(environment: environment, now: now)
        let result: Result<Void, TelemetrySendError>
        do {
            result = .success(try await transport.send(try payload.json()))
        } catch let error as TelemetrySendError {
            result = .failure(error)
        } catch {
            result = .failure(.retryable)
        }
        return state.withLock { s -> Outcome in
            s.sending = false
            guard s.generation == generation else { return .notConsented } // revoked meanwhile: forget it
            switch result {
            case .success:
                s.persisted.lastSent = now
                s.persisted.lastPayload = payload
                s.persisted.failures = 0
                s.persisted.nextAttempt = nil
                save(s.persisted)
                telemetryLog.info("report sent (\(payload.latency.count) metrics)")
                return .sent
            case .failure(.rejected(let status)):
                // The server will never take this payload (schema mismatch): drop it rather than retry forever.
                s.persisted.failures = 0
                s.persisted.nextAttempt = nil
                save(s.persisted)
                telemetryLog.error("report rejected: HTTP \(status)")
                return .dropped
            case .failure(.retryable):
                s.persisted.aggregate.absorb(aggregate)
                s.persisted.failures += 1
                let pause = min(policy.retryBase * pow(2, Double(s.persisted.failures - 1)), policy.retryMax)
                let next = now.addingTimeInterval(pause)
                s.persisted.nextAttempt = next
                save(s.persisted)
                telemetryLog.info("report not sent, retry in \(Int(pause)) s")
                return .retryAt(next)
            }
        }
    }

    // MARK: File

    private static let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .secondsSince1970
        return d
    }()

    /// Caller holds the lock. A few KB, atomic replace.
    private func save(_ persisted: Persisted) {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .secondsSince1970
        encoder.outputFormatting = [.sortedKeys]
        do {
            try FileManager.default.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try encoder.encode(persisted).write(to: fileURL, options: .atomic)
        } catch {
            telemetryLog.error("save failed: \(error.localizedDescription, privacy: .public)")
        }
    }
}

extension TelemetryAggregate {
    /// Puts back a period whose send failed (values recorded meanwhile stay; the older start wins).
    mutating func absorb(_ other: TelemetryAggregate) {
        for (key, sparse) in other.histograms {
            var merged = histograms[key].map(LatencyHistogram.init) ?? LatencyHistogram()
            merged.merge(LatencyHistogram(sparse))
            histograms[key] = merged.sparse
        }
        for (key, record) in other.placements {
            guard var mine = placements[key] else {
                placements[key] = record
                continue
            }
            mine.loads += record.loads
            mine.cpuBridge = mine.cpuBridge || record.cpuBridge
            if let ms = record.prepareMs { mine.prepareMs = max(mine.prepareMs ?? 0, ms) }
            placements[key] = mine
        }
        periodStart = [periodStart, other.periodStart].compactMap(\.self).min()
    }
}
