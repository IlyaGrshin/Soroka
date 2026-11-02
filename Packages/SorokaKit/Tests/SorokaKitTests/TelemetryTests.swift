import CryptoKit
import Foundation
import Synchronization
import Testing
@testable import SorokaCore
@testable import SorokaMetrics
@testable import SorokaTelemetry

// MARK: - Helpers

private func histogram(_ values: [Double]) -> LatencyHistogram {
    var h = LatencyHistogram()
    for v in values { h.record(v) }
    return h
}

private let environment = TelemetryEnvironment(
    machine: .init(model: "Mac16,10", chip: "Apple M4 Pro", ramGB: 48, macOS: "27.0", macOSBuild: "27A100",
                   uiLanguage: "ru"),
    app: .init(version: "0.3.0-beta1", build: "14", channel: "beta"),
    packs: [.init(id: "core", version: "a1b2c3"), .init(id: "ru", version: "d4e5f6")])

/// Records sent bodies; fails with `failure` while it is set.
private final class MockTransport: TelemetryTransport {
    let sent = Mutex<[Data]>([])
    let failure = Mutex<TelemetrySendError?>(nil)

    func send(_ body: Data) async throws {
        if let error = failure.withLock({ $0 }) { throw error }
        sent.withLock { $0.append(body) }
    }

    var sentCount: Int { sent.withLock { $0.count } }
}

/// One of everything the app records, plus keys that must never leave the Mac.
private func sampleDrain() -> [String: LatencyHistogram] {
    [
        "dictation.e2e_ms": histogram([200, 250, 300, 900]),
        "asr.encoder_ms[gigaam_v3_e2e_rnnt@coreml:fp16_ane]": histogram([12, 14]),
        "dictation.speculative_hit": histogram([1, 0, 1, 1]),
        "insert.accessibility": histogram([1, 1, 1]),
        "insert.pasteboard": histogram([1]),
        "mic.device_change": histogram([1, 1]),
        "dictation.audio_s": histogram([30, 200, 100]), // 5.5 min → bucket 5
        "calls.duration_s": histogram([1800, 900]),     // 45 min → bucket 30
        "error.dictation[SorokaError.audio]": histogram([1, 1]),
        // Never collected: bench-only family, a key with free text, an error without a code.
        "whisper.encoder_ms[large]": histogram([100]),
        "dictation.e2e_ms[Привет, это текст]": histogram([1]),
        "error.dictation": histogram([1]),
    ]
}

// MARK: - Aggregation

@Suite struct TelemetryAggregationTests {
    @Test func mergesPeriodsAndBuildsReport() throws {
        var aggregate = TelemetryAggregate()
        let start = Date(timeIntervalSince1970: 1_000_000)
        aggregate.merge(sampleDrain(), now: start)
        aggregate.merge(["dictation.e2e_ms": histogram([280])], now: start.addingTimeInterval(3600))
        aggregate.recordLoad(asset: "gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc", unit: "neuralEngine", source: "jit",
                             bridged: true, milliseconds: 61_234, now: start)
        aggregate.recordLoad(asset: "gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc", unit: "neuralEngine", source: "cache",
                             bridged: false, milliseconds: 40, now: start)
        aggregate.recordLoad(asset: "/Users/someone/secret.mlmodelc", unit: "neuralEngine", source: "jit", bridged: false,
                             milliseconds: 1, now: start) // a path is not an asset name
        #expect(aggregate.periodStart == start)
        #expect(aggregate.histograms["whisper.encoder_ms[large]"] == nil)
        #expect(aggregate.histograms["dictation.e2e_ms[Привет, это текст]"] == nil)
        #expect(aggregate.histograms["error.dictation"] == nil)

        let payload = aggregate.payload(environment: environment, now: start.addingTimeInterval(86_400 + 60))
        #expect(payload.schema == 1)
        #expect(payload.periodDays == 2)
        let e2e = try #require(payload.latency["dictation.e2e_ms"])
        #expect(e2e.n == 5)
        #expect(abs(e2e.p50 - 280) / 280 < 0.02)
        #expect(e2e.max == 900)
        #expect(payload.latency["asr.encoder_ms[gigaam_v3_e2e_rnnt@coreml:fp16_ane]"]?.n == 2)
        #expect(payload.shares["dictation.speculative_hit"] == .init(n: 4, hits: 3))
        #expect(payload.counts["insert.accessibility"] == 3)
        #expect(payload.counts["insert.pasteboard"] == 1)
        #expect(payload.counts["mic.device_change"] == 2)
        #expect(payload.usage == .init(dictations: 3, dictationMinutes: 5, calls: 2, callMinutes: 30))
        #expect(payload.errors == ["dictation.SorokaError.audio": 2])
        // Usage totals are buckets only, never their exact durations.
        #expect(payload.latency["dictation.audio_s"] == nil && payload.latency["calls.duration_s"] == nil)
        let placement = try #require(payload.placement.first)
        #expect(payload.placement.count == 1)
        #expect(placement.loads == 2 && placement.cpuBridge && placement.source == "cache")
        #expect(placement.prepareMs == 61_200)
    }

    @Test func newCountersAndFlagsGoToTheirSections() {
        var aggregate = TelemetryAggregate()
        let start = Date(timeIntervalSince1970: 1_000_000)
        aggregate.merge([
            "mic.no_input": histogram([1, 1]), "mic.zeros_muted": histogram([1]), "model.ane_recompiled": histogram([1]),
            "dictation.voice_command": histogram([1, 1, 1]), "dictation.hotkey_wait_ms": histogram([2, 40_000]),
            "mic.no_input_bluetooth": histogram([1, 1]), "mic.format_rebuild": histogram([1]),
        ], now: start)
        var withSettings = environment
        withSettings.settings = ["dictation.auto_punctuation": true, "mic.chosen_manually": false, "Мой секрет": true]
        let payload = aggregate.payload(environment: withSettings, now: start.addingTimeInterval(86_400))
        #expect(payload.counts["mic.no_input"] == 2) // a count now, not a latency row
        #expect(payload.latency["mic.no_input"] == nil)
        #expect(payload.counts["mic.zeros_muted"] == 1 && payload.counts["model.ane_recompiled"] == 1)
        #expect(payload.counts["mic.no_input_bluetooth"] == 2 && payload.counts["mic.format_rebuild"] == 1)
        #expect(payload.counts["dictation.voice_command"] == 3)
        // Settings: once per report, and only well-formed keys.
        #expect(payload.shares["dictation.auto_punctuation"] == .init(n: 1, hits: 1))
        #expect(payload.shares["mic.chosen_manually"] == .init(n: 1, hits: 0))
        #expect(payload.shares["Мой секрет"] == nil)
        #expect(payload.latency["dictation.hotkey_wait_ms"]?.max == 40_000)
    }

    @Test func roundsToThreeSignificantDigits() {
        #expect(TelemetryRules.round3(1234.5) == 1230)
        #expect(TelemetryRules.round3(12.345) == 12.3)
        #expect(TelemetryRules.round3(0.012345) == 0.0123)
        #expect(TelemetryRules.round3(0) == 0)
    }

    @Test func roundsRAMAndBuckets() {
        #expect(TelemetryRules.ramGB(bytes: 17_179_869_184) == 16)
        #expect(TelemetryRules.ramGB(bytes: 51_539_607_552) == 48)
        #expect(TelemetryRules.ramGB(bytes: 25_000_000_000) == 24)
        #expect(TelemetryRules.bucket(0.4, TelemetryRules.dictationMinuteBuckets) == 0)
        #expect(TelemetryRules.bucket(14.9, TelemetryRules.dictationMinuteBuckets) == 5)
        #expect(TelemetryRules.bucket(10_000, TelemetryRules.callMinuteBuckets) == 960)
    }

    @Test func sparseHistogramRoundTrips() throws {
        let h = histogram([0.5, 12, 12, 300, 4000])
        let back = LatencyHistogram(h.sparse)
        #expect(back == h)
        let json = try JSONEncoder().encode(h.sparse)
        #expect(json.count < 200) // 5 values, not 1 800 buckets
        #expect(LatencyHistogram(LatencyHistogram().sparse) == LatencyHistogram())
    }

    @Test func recorderDrainsPeriodButKeepsLaunch() {
        let recorder = PerfRecorder()
        recorder.record("dictation.e2e_ms", 100)
        #expect(recorder.drainPeriod()["dictation.e2e_ms"]?.count == 1)
        #expect(recorder.drainPeriod().isEmpty)
        recorder.record("dictation.e2e_ms", 200)
        #expect(recorder.drainPeriod()["dictation.e2e_ms"]?.count == 1)
        #expect(recorder.snapshot()["dictation.e2e_ms"]?.count == 2)
    }
}

// MARK: - Privacy: what the schema can carry

@Suite struct TelemetrySchemaTests {
    /// Every JSON path that may hold a string. Dictionary keys (`latency.*` …) are checked separately against
    /// `TelemetryRules`. A new String field fails this test until it is added here and to the privacy contract.
    static let allowedStringPaths: Set<String> = [
        "machine.model", "machine.chip", "machine.macos", "machine.macos_build", "machine.ui_language",
        "app.version", "app.build", "app.channel",
        "packs[].id", "packs[].version",
        "placement[].asset", "placement[].unit", "placement[].source",
    ]

    /// Every field the schema has (all levels). Adding one fails here: update the Worker's validator, the privacy
    /// contract (plan.md, TelemetryPayload.swift) and bump `schema`.
    static let allFields: Set<String> = [
        "schema", "period_days", "machine", "app", "packs", "latency", "shares", "counts", "usage", "placement", "errors",
        "machine.model", "machine.chip", "machine.ram_gb", "machine.macos", "machine.macos_build", "machine.ui_language",
        "app.version", "app.build", "app.channel", "packs[].id", "packs[].version",
        "latency.*", "latency.*.n", "latency.*.p50", "latency.*.p95", "latency.*.max",
        "shares.*", "shares.*.n", "shares.*.hits", "counts.*", "errors.*",
        "usage.dictations", "usage.dictation_minutes", "usage.calls", "usage.call_minutes",
        "placement[].asset", "placement[].unit", "placement[].source", "placement[].loads", "placement[].cpu_bridge",
        "placement[].prepare_ms",
    ]

    static let forbiddenWords = ["text", "audio", "key", "user", "host", "name", "serial", "uuid", "bundle", "window",
                                 "document", "title", "path", "ip", "time", "date", "install", "id", "app_name"]

    private func fullPayload() -> TelemetryPayload {
        var aggregate = TelemetryAggregate()
        aggregate.merge(sampleDrain(), now: Date())
        aggregate.recordLoad(asset: "silero_vad.mlmodelc", unit: "cpu", source: "jit", bridged: false, milliseconds: 900,
                             now: Date())
        return aggregate.payload(environment: environment, now: Date())
    }

    /// (path, value) for every leaf; dictionary keys become `*`, array elements `[]`.
    private func leaves(_ value: Any, _ path: String, into out: inout [(String, Any)], objects: Set<String>) {
        if let dict = value as? [String: Any] {
            for (key, child) in dict {
                let segment = objects.contains(path) ? "*" : key
                let next = path.isEmpty ? segment : "\(path).\(segment)"
                out.append((next, child))
                leaves(child, next, into: &out, objects: objects)
            }
        } else if let array = value as? [Any] {
            for child in array { leaves(child, path + "[]", into: &out, objects: objects) }
        }
    }

    @Test func onlyAllowListedStringFields() throws {
        let json = try JSONSerialization.jsonObject(with: try fullPayload().json())
        var all: [(String, Any)] = []
        leaves(json, "", into: &all, objects: ["latency", "shares", "counts", "errors"])
        let paths = Set(all.map(\.0))
        #expect(paths == Self.allFields, "schema changed: \(paths.symmetricDifference(Self.allFields).sorted())")
        let stringPaths = Set(all.filter { $0.1 is String }.map(\.0))
        #expect(stringPaths.isSubset(of: Self.allowedStringPaths),
                "unexpected string fields: \(stringPaths.subtracting(Self.allowedStringPaths).sorted())")
    }

    @Test func fieldNamesCarryNoIdentifiers() {
        for field in Self.allFields {
            let name = field.split(separator: ".").last.map(String.init)?.replacingOccurrences(of: "[]", with: "") ?? field
            let tokens = Set(name.split(separator: "_").map(String.init))
            for word in Self.forbiddenWords where tokens.contains(word) && field != "packs[].id" {
                Issue.record("field \(field) looks like \(word)")
            }
        }
    }

    @Test func stringValuesAreValidated() {
        var payload = fullPayload()
        payload.machine.model = "Ilya's MacBook Pro"
        payload.machine.chip = "Apple M4 Pro (serial C02XYZ)"
        payload.machine.uiLanguage = "de"
        payload.app.channel = "nightly"
        payload.app.version = "0.3.0 (/Users/ilya)"
        payload.packs.append(.init(id: "/etc/passwd", version: "1"))
        payload.latency["dictation.e2e_ms[Привет, мир]"] = .init(n: 1, p50: 1, p95: 1, max: 1)
        payload.counts["typed text"] = 1
        payload.errors["dictation.SorokaError.audio(\"/Users/x\")"] = 1
        payload.placement.append(.init(asset: "~/Documents/a.mlmodelc", unit: "neuralEngine", source: "jit", loads: 1,
                                       cpuBridge: false, prepareMs: nil))
        let v = payload.validated()
        #expect(v.machine.model == "unknown" && v.machine.chip == "unknown" && v.machine.uiLanguage == "other")
        #expect(v.app.channel == "dev" && v.app.version == "unknown")
        #expect(v.packs.allSatisfy { TelemetryRules.packIDs.contains($0.id) })
        #expect(v.latency.keys.allSatisfy(TelemetryRules.isMetricKey))
        #expect(v.counts["typed text"] == nil)
        #expect(v.errors.count == 1)
        #expect(v.placement.allSatisfy { !$0.asset.contains("/") })
    }

    @Test func staysUnderSizeLimit() throws {
        var payload = fullPayload()
        for i in 0..<2000 { payload.latency["dictation.m\(i)_ms"] = .init(n: i + 1, p50: 1, p95: 2, max: 3) }
        let v = payload.validated()
        #expect(try v.json().count <= TelemetryPayload.maxBytes)
        #expect(v.latency["dictation.m1999_ms"] != nil) // the best-sampled entries stay
    }

    /// The Worker's test fixture (Tools/cloudflare/nest-worker/test/report-v1.json) is a report this app could send:
    /// it decodes, survives `validated()` unchanged and has every field the schema has.
    @Test func workerFixtureMatchesSchema() throws {
        var url = URL(filePath: #filePath)
        for _ in 0..<5 { url = url.deletingLastPathComponent() } // Packages/SorokaKit/Tests/SorokaKitTests/x.swift → repo
        let data = try Data(contentsOf: url.appending(path: "Tools/cloudflare/nest-worker/test/report-v1.json"))
        let payload = try JSONDecoder().decode(TelemetryPayload.self, from: data)
        #expect(payload.validated() == payload)
        var all: [(String, Any)] = []
        leaves(try JSONSerialization.jsonObject(with: data), "", into: &all, objects: ["latency", "shares", "counts", "errors"])
        #expect(Set(all.map(\.0)) == Self.allFields)
    }

    @Test func capsEntriesPerSection() {
        var payload = fullPayload()
        for i in 0..<300 { payload.counts["insert.e\(i)"] = i + 1 }
        let v = payload.validated()
        #expect(v.counts.count == TelemetryRules.maxCounts)
        #expect(v.counts["insert.e299"] == 300)
    }

    @Test func errorCodesNeverCarryMessages() {
        #expect(ErrorCode.of(SorokaError.audio("/Users/ilya/Привет.wav")) == "SorokaError.audio")
        #expect(ErrorCode.of(URLError(.notConnectedToInternet)) == "NSURLErrorDomain.-1009")
        #expect(ErrorCode.of(CancellationError()).hasSuffix("CancellationError.1"))
        enum Plain: Error { case broken }
        #expect(ErrorCode.of(Plain.broken) == "Plain.broken")
        enum Described: Error, CustomStringConvertible {
            case secret
            var description: String { "secret text" }
        }
        #expect(ErrorCode.of(Described.secret) == "Described")
        let recorder = PerfRecorder()
        recorder.recordError(SorokaError.modelNotFound("/private/path"), area: "engine")
        #expect(recorder.snapshot().keys.sorted() == ["error.engine[SorokaError.modelNotFound]"])
        #expect(MetricKey("error.engine[SorokaError.modelNotFound]").unit == .events)
    }
}

// MARK: - Consent and sending

@Suite struct TelemetryStoreTests {
    let day: TimeInterval = 86_400
    let tmp = TemporaryDirectory("soroka-telemetry")
    var file: URL { tmp.appending(path: "telemetry.json") }

    @Test func nothingWithoutConsent() async throws {
        let transport = MockTransport()
        let store = TelemetryStore(fileURL: file, transport: transport)
        let start = Date()
        store.collect(sampleDrain(), consented: false, now: start)
        store.recordLoad(asset: "a.mlmodelc", unit: "cpu", source: "jit", bridged: false, milliseconds: 1, consented: false)
        #expect(store.pendingPayload(environment: environment) == nil)
        #expect(!FileManager.default.fileExists(atPath: file.path()))
        let outcome = await store.sendIfDue(environment: environment, consented: false, force: true,
                                            now: start.addingTimeInterval(2 * day))
        #expect(outcome == .notConsented)
        #expect(transport.sentCount == 0)
    }

    @Test func revokingConsentDeletesPendingData() async throws {
        let transport = MockTransport()
        let start = Date()
        let store = TelemetryStore(fileURL: file, transport: transport)
        store.collect(sampleDrain(), consented: true, now: start)
        #expect(FileManager.default.fileExists(atPath: file.path()))
        #expect(store.pendingPayload(environment: environment) != nil)
        store.revokeConsent()
        #expect(!FileManager.default.fileExists(atPath: file.path()))
        #expect(store.pendingPayload(environment: environment) == nil)
        #expect(store.lastPayload == nil)
        // A new store reading the same place finds nothing either.
        let reopened = TelemetryStore(fileURL: file, transport: transport)
        #expect(reopened.pendingPayload(environment: environment) == nil)
    }

    @Test func sendsOncePerDayAndRotates() async throws {
        let transport = MockTransport()
        let store = TelemetryStore(fileURL: file, transport: transport)
        let start = Date(timeIntervalSince1970: 2_000_000_000)
        store.collect(sampleDrain(), consented: true, now: start)
        #expect(await store.sendIfDue(environment: environment, consented: true, now: start.addingTimeInterval(3600)) == .notDue)
        #expect(await store.sendIfDue(environment: environment, consented: true, now: start.addingTimeInterval(day)) == .sent)
        #expect(transport.sentCount == 1)
        let sent = try JSONDecoder().decode(TelemetryPayload.self, from: transport.sent.withLock { $0[0] })
        #expect(sent.latency["dictation.e2e_ms"]?.n == 4)
        #expect(store.lastPayload == sent)
        #expect(store.pendingPayload(environment: environment) == nil) // a new period starts empty
        // The next period: collected right away, but the next report waits a day after the last one.
        store.collect(["dictation.e2e_ms": histogram([100])], consented: true, now: start.addingTimeInterval(day + 60))
        #expect(await store.sendIfDue(environment: environment, consented: true,
                                      now: start.addingTimeInterval(day + 7200)) == .notDue)
        #expect(await store.sendIfDue(environment: environment, consented: true,
                                      now: start.addingTimeInterval(2 * day + 120)) == .sent)
        #expect(transport.sentCount == 2)
        // Persisted between launches.
        let reopened = TelemetryStore(fileURL: file, transport: transport)
        #expect(reopened.lastPayload?.latency["dictation.e2e_ms"]?.n == 1)
    }

    @Test func retriesWithBackoffThenDropsOldData() async throws {
        let transport = MockTransport()
        transport.failure.withLock { $0 = .retryable }
        let store = TelemetryStore(fileURL: file, transport: transport)
        let start = Date(timeIntervalSince1970: 2_000_000_000)
        store.collect(sampleDrain(), consented: true, now: start)
        let first = start.addingTimeInterval(day)
        #expect(await store.sendIfDue(environment: environment, consented: true, now: first)
                == .retryAt(first.addingTimeInterval(300)))
        // Data is kept for the retry; values recorded meanwhile are merged in.
        store.collect(["dictation.e2e_ms": histogram([100])], consented: true, now: first)
        #expect(store.pendingPayload(environment: environment, now: first)?.latency["dictation.e2e_ms"]?.n == 5)
        #expect(await store.sendIfDue(environment: environment, consented: true, now: first.addingTimeInterval(60)) == .notDue)
        let second = first.addingTimeInterval(301)
        #expect(await store.sendIfDue(environment: environment, consented: true, now: second)
                == .retryAt(second.addingTimeInterval(600)))
        // Offline for a week: the period is dropped, not queued forever.
        #expect(await store.sendIfDue(environment: environment, consented: true,
                                      now: start.addingTimeInterval(8 * day)) == .dropped)
        #expect(store.pendingPayload(environment: environment) == nil)
        #expect(transport.sentCount == 0)
    }

    @Test func rejectedReportIsDropped() async throws {
        let transport = MockTransport()
        transport.failure.withLock { $0 = .rejected(400) }
        let store = TelemetryStore(fileURL: file, transport: transport)
        store.collect(sampleDrain(), consented: true)
        #expect(await store.sendIfDue(environment: environment, consented: true, force: true) == .dropped)
        #expect(store.pendingPayload(environment: environment) == nil)
    }
}

// MARK: - Wire format

private let capturedRequests = Mutex<[(URLRequest, Data)]>([])

private final class TelemetryProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { request.url?.host() == "telemetry.test" }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        var body = request.httpBody ?? Data()
        if body.isEmpty, let stream = request.httpBodyStream {
            stream.open()
            var buffer = [UInt8](repeating: 0, count: 4096)
            while stream.hasBytesAvailable {
                let n = stream.read(&buffer, maxLength: buffer.count)
                if n <= 0 { break }
                body.append(buffer, count: n)
            }
            stream.close()
        }
        capturedRequests.withLock { $0.append((request, body)) }
        let status = request.value(forHTTPHeaderField: "X-Test-Status").flatMap(Int.init) ?? 204
        let response = HTTPURLResponse(url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: [:])!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

@Suite(.serialized) struct TelemetryTransportTests {
    @Test func signsBodyLikeTheWorker() async throws {
        let key = Data(repeating: 9, count: 32)
        let transport = NestTelemetryTransport(baseURL: URL(string: "https://telemetry.test")!, hmacKey: key,
                                               appVersion: "0.3.0", protocolClasses: [TelemetryProtocol.self])
        let body = Data(#"{"schema":1}"#.utf8)
        try await transport.send(body)
        let (request, received) = try #require(capturedRequests.withLock { $0.last })
        #expect(request.httpMethod == "POST")
        #expect(request.url?.path() == "/t/v1")
        #expect(received == body)
        #expect(request.value(forHTTPHeaderField: "User-Agent") == "Soroka/0.3.0")
        #expect(request.value(forHTTPHeaderField: "Cookie") == nil)
        let time = try #require(request.value(forHTTPHeaderField: "X-Soroka-Time").flatMap(Int.init))
        // Independent recomputation: HMAC(key, "POST\n/t/v1\n<time>\n<sha256(body) hex>").
        let bodyHash = SHA256.hash(data: body).map { String(format: "%02x", $0) }.joined()
        let mac = HMAC<SHA256>.authenticationCode(for: Data("POST\n/t/v1\n\(time)\n\(bodyHash)".utf8),
                                                  using: SymmetricKey(data: key))
        #expect(request.value(forHTTPHeaderField: "X-Soroka-Auth") == Data(mac).map { String(format: "%02x", $0) }.joined())
    }

    @Test func refusesUnconfiguredHostAndOversizedBodies() async {
        let none = NestTelemetryTransport(baseURL: URL(string: "about:blank")!, hmacKey: Data(), appVersion: "1")
        #expect(!none.isConfigured)
        await #expect(throws: TelemetrySendError.rejected(0)) { try await none.send(Data("{}".utf8)) }
        let http = NestTelemetryTransport(baseURL: URL(string: "http://example.test")!, hmacKey: Data([1]), appVersion: "1")
        #expect(!http.isConfigured)
        let ok = NestTelemetryTransport(baseURL: URL(string: "https://telemetry.test")!, hmacKey: Data([1]), appVersion: "1",
                                        protocolClasses: [TelemetryProtocol.self])
        await #expect(throws: TelemetrySendError.rejected(413)) {
            try await ok.send(Data(count: TelemetryPayload.maxBytes + 1))
        }
    }
}
