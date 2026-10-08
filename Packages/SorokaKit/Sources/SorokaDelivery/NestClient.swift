import CryptoKit
import Foundation
import Synchronization

/// Requests to the model host (`Tools/cloudflare/nest-worker`): every request carries only
/// `User-Agent: Soroka/<version>`, `X-Soroka-Time` (unix seconds) and `X-Soroka-Auth` = hex HMAC-SHA256(key,
/// "METHOD\npath\ntime") — no identifiers, cookies or caches (ephemeral session). Any other host is refused.
public struct NestSigner: Sendable {
    public let baseURL: URL
    let key: SymmetricKey
    public let appVersion: String

    public init(baseURL: URL, hmacKey: Data, appVersion: String) {
        self.baseURL = baseURL
        key = SymmetricKey(data: hmacKey)
        self.appVersion = appVersion
    }

    public static func signature(key: SymmetricKey, method: String, path: String, time: Int) -> String {
        Data(HMAC<SHA256>.authenticationCode(for: Data("\(method)\n\(path)\n\(time)".utf8), using: key)).hex
    }

    /// Signed request for the object `path` ("manifest/latest.json"), optionally from byte `offset`.
    public func request(_ path: String, method: String = "GET", offset: Int64 = 0, now: Date = Date()) throws -> URLRequest {
        let clean = path.split(separator: "/").filter { $0 != "." && $0 != ".." }.joined(separator: "/")
        guard !clean.isEmpty, baseURL.scheme == "https" || ["127.0.0.1", "localhost"].contains(baseURL.host() ?? "") else {
            throw DeliveryError.invalidData(String(localized: "адрес \(path)", bundle: .module, comment: "Invalid download address"))
        }
        let url = baseURL.appending(path: clean)
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalAndRemoteCacheData, timeoutInterval: 60)
        request.httpMethod = method
        let time = Int(now.timeIntervalSince1970)
        request.setValue("Soroka/\(appVersion)", forHTTPHeaderField: "User-Agent")
        request.setValue(String(time), forHTTPHeaderField: "X-Soroka-Time")
        request.setValue(Self.signature(key: key, method: method, path: url.path(percentEncoded: true), time: time),
                         forHTTPHeaderField: "X-Soroka-Auth")
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        if offset > 0 { request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range") }
        request.httpShouldHandleCookies = false
        return request
    }
}

/// URLProtocol classes for tests (`URLSessionConfiguration.protocolClasses`).
public struct TestProtocols: @unchecked Sendable {
    public let classes: [AnyClass]
    public init(_ classes: [AnyClass]) { self.classes = classes }
}

enum NestSession {
    static func make(protocols: TestProtocols?, allowsExpensive: Bool = true, allowsConstrained: Bool = true) -> URLSession {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.allowsExpensiveNetworkAccess = allowsExpensive
        configuration.allowsConstrainedNetworkAccess = allowsConstrained
        configuration.httpCookieStorage = nil
        configuration.httpShouldSetCookies = false
        configuration.urlCache = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        configuration.httpAdditionalHeaders = [:]
        configuration.timeoutIntervalForRequest = 60
        configuration.waitsForConnectivity = false
        if let protocols { configuration.protocolClasses = protocols.classes }
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        return URLSession(configuration: configuration, delegate: nil, delegateQueue: queue)
    }

    static func check(_ response: URLResponse, path: String) throws -> HTTPURLResponse {
        guard let http = response as? HTTPURLResponse else { throw DeliveryError.network(String(localized: "нет ответа HTTP", bundle: .module)) }
        switch http.statusCode {
        case 200, 206: return http
        case 404, 403, 401: throw DeliveryError.notFound(path)
        default: throw DeliveryError.http(http.statusCode)
        }
    }

    /// Maps transport errors to `DeliveryError` (offline, cancelled, other).
    static func map(_ error: any Error) -> any Error {
        if error is DeliveryError { return error }
        guard let url = error as? URLError else { return error }
        // Refused by `allowsExpensiveNetworkAccess` / `allowsConstrainedNetworkAccess` (background updates).
        if url.networkUnavailableReason == .expensive || url.networkUnavailableReason == .constrained {
            return DeliveryError.restrictedNetwork
        }
        switch url.code {
        case .cancelled: return DeliveryError.cancelled
        case .notConnectedToInternet, .networkConnectionLost, .cannotFindHost, .cannotConnectToHost, .dnsLookupFailed,
             .timedOut, .internationalRoamingOff, .dataNotAllowed:
            return url.code == .notConnectedToInternet || url.code == .dataNotAllowed ? DeliveryError.offline
                : DeliveryError.network(url.localizedDescription)
        default: return DeliveryError.network(url.localizedDescription)
        }
    }

    static func isRetryable(_ error: any Error) -> Bool {
        switch error as? DeliveryError {
        case .offline?, .network?: true
        case .http(let code)?: code >= 500 || code == 429
        case .sizeMismatch?, .checksumMismatch?: true
        default: false
        }
    }
}

/// Streams one HTTP body into a file at a byte offset (task delegate; callbacks run on the session's serial queue),
/// hashing as it writes. A 200 to a range request restarts the part from its first byte.
final class PartReceiver: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    struct Outcome {
        var hasher: SHA256
    }

    private let handle: FileHandle
    private let partStart: Int64
    private let resumeFrom: Int64
    private var hasher: SHA256
    private var failure: (any Error)?
    private let onBytes: @Sendable (Int64) -> Void
    private let continuation = Mutex<CheckedContinuation<Outcome, any Error>?>(nil)

    /// `hasher` already holds the part's first `resumeFrom` bytes, which are on disk at `partStart`.
    init(file: URL, partStart: Int64, resumeFrom: Int64, hasher: SHA256, onBytes: @escaping @Sendable (Int64) -> Void) throws {
        handle = try FileHandle(forWritingTo: file)
        try handle.truncate(atOffset: UInt64(partStart + resumeFrom))
        try handle.seek(toOffset: UInt64(partStart + resumeFrom))
        self.partStart = partStart
        self.resumeFrom = resumeFrom
        self.hasher = hasher
        self.onBytes = onBytes
    }

    func run(_ task: URLSessionDataTask) async throws -> Outcome {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (c: CheckedContinuation<Outcome, any Error>) in
                continuation.withLock { $0 = c }
                task.delegate = self
                task.resume()
            }
        } onCancel: {
            task.cancel()
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse) async
        -> URLSession.ResponseDisposition {
        do {
            let http = try NestSession.check(response, path: dataTask.originalRequest?.url?.path() ?? "")
            if resumeFrom > 0, http.statusCode == 200 {
                // The range was ignored: the body is the whole part.
                try handle.truncate(atOffset: UInt64(partStart))
                try handle.seek(toOffset: UInt64(partStart))
                hasher = SHA256()
                onBytes(-resumeFrom)
            }
            return .allow
        } catch {
            failure = error
            return .cancel
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard failure == nil else { return }
        do {
            try handle.write(contentsOf: data)
            hasher.update(data: data)
            onBytes(Int64(data.count))
        } catch {
            failure = DeliveryError.extraction(String(localized: "запись на диск: \(error.localizedDescription)", bundle: .module))
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
        try? handle.synchronize()
        try? handle.close()
        let result: Result<Outcome, any Error>
        if let failure {
            result = .failure(failure)
        } else if let error {
            result = .failure(NestSession.map(error))
        } else {
            result = .success(Outcome(hasher: hasher))
        }
        let c = continuation.withLock { c -> CheckedContinuation<Outcome, any Error>? in
            defer { c = nil }
            return c
        }
        c?.resume(with: result)
    }
}
