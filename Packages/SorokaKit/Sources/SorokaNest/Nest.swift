import CryptoKit
import Foundation

/// Signing for the model host (`Tools/cloudflare/nest-worker`), shared by the model downloads (SorokaDelivery) and the
/// opt-in technical metrics (SorokaTelemetry). Every request carries only `User-Agent: Soroka/<version>`,
/// `X-Soroka-Time` (unix seconds) and `X-Soroka-Auth` = hex HMAC-SHA256(key, "METHOD\npath\ntime"), with
/// "\n<hex SHA-256 of the body>" appended for a request with a body — no identifiers, cookies or caches.
public struct NestSigner: Sendable {
    public let baseURL: URL
    let key: SymmetricKey
    public let appVersion: String

    public init(baseURL: URL, hmacKey: Data, appVersion: String) {
        self.baseURL = baseURL
        key = SymmetricKey(data: hmacKey)
        self.appVersion = appVersion
    }

    public var hasKey: Bool { key.bitCount > 0 }

    /// https, or a local test server; any other host is refused.
    public var isAllowedHost: Bool {
        baseURL.scheme == "https" || ["127.0.0.1", "localhost"].contains(baseURL.host() ?? "")
    }

    public static func signature(key: SymmetricKey, method: String, path: String, time: Int,
                                 bodySHA256: String? = nil) -> String {
        var message = "\(method)\n\(path)\n\(time)"
        if let bodySHA256 { message += "\n\(bodySHA256)" }
        return Data(HMAC<SHA256>.authenticationCode(for: Data(message.utf8), using: key)).hex
    }

    /// A request for `url` with the three headers set, cookies off and caches ignored.
    public func signedRequest(_ url: URL, method: String, timeout: TimeInterval, bodySHA256: String? = nil,
                              now: Date = Date()) -> URLRequest {
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalAndRemoteCacheData, timeoutInterval: timeout)
        request.httpMethod = method
        request.httpShouldHandleCookies = false
        let time = Int(now.timeIntervalSince1970)
        request.setValue("Soroka/\(appVersion)", forHTTPHeaderField: "User-Agent")
        request.setValue(String(time), forHTTPHeaderField: "X-Soroka-Time")
        request.setValue(Self.signature(key: key, method: method, path: url.path(percentEncoded: true), time: time,
                                        bodySHA256: bodySHA256),
                         forHTTPHeaderField: "X-Soroka-Auth")
        return request
    }
}

extension URLSessionConfiguration {
    /// Session configuration for the model host: ephemeral, no cookies, caches or extra headers, no waiting for
    /// connectivity. Callers add their own network policy.
    /// - Parameter protocolClasses: URLProtocol stubs for tests.
    public static func nest(timeout: TimeInterval, protocolClasses: [AnyClass]? = nil) -> URLSessionConfiguration {
        let configuration: URLSessionConfiguration = .ephemeral
        configuration.httpCookieStorage = nil
        configuration.httpShouldSetCookies = false
        configuration.urlCache = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        configuration.httpAdditionalHeaders = [:]
        configuration.timeoutIntervalForRequest = timeout
        configuration.waitsForConnectivity = false
        if let protocolClasses { configuration.protocolClasses = protocolClasses }
        return configuration
    }
}

extension Sequence where Element == UInt8 {
    /// Lowercase hex, no separators (digests, MACs, keys).
    public var hex: String { map { String(format: "%02x", $0) }.joined() }
}

extension Data {
    /// Bytes of a hex string (even length, no separators); nil if malformed.
    public init?(hex: String) {
        let chars = Array(hex.utf8)
        guard chars.count % 2 == 0 else { return nil }
        var bytes = [UInt8]()
        bytes.reserveCapacity(chars.count / 2)
        func value(_ c: UInt8) -> UInt8? {
            switch c {
            case 48...57: c - 48
            case 65...70: c - 55
            case 97...102: c - 87
            default: nil
            }
        }
        var i = 0
        while i < chars.count {
            guard let hi = value(chars[i]), let lo = value(chars[i + 1]) else { return nil }
            bytes.append(hi << 4 | lo)
            i += 2
        }
        self.init(bytes)
    }
}
