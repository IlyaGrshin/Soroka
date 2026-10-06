import CryptoKit
import Foundation

public enum TelemetrySendError: Error, Sendable, Equatable {
    /// Offline, timeout, 5xx, 429: try again later.
    case retryable
    /// The server refused this payload (4xx): don't send it again.
    case rejected(Int)
}

/// Delivers one JSON report.
public protocol TelemetryTransport: Sendable {
    func send(_ body: Data) async throws
}

/// POST `<SorokaModelsURL>/t/v1` (the soroka-nest Worker), signed like the model downloads (`NestSigner`) plus the
/// body hash: `X-Soroka-Auth` = hex HMAC-SHA256(key, "POST\n/t/v1\n<time>\n<hex SHA-256 of the body>"). Headers:
/// `User-Agent: Soroka/<version>`, `X-Soroka-Time`, `X-Soroka-Auth`, `Content-Type`; ephemeral session, no cookies,
/// caches or credentials. The key only keeps random traffic off the endpoint (it ships inside the app).
public struct NestTelemetryTransport: TelemetryTransport {
    public static let path = "t/v1"

    let baseURL: URL
    let key: SymmetricKey
    let appVersion: String
    let session: URLSession

    /// `protocolClasses`: URLProtocol stubs for tests.
    public init(baseURL: URL, hmacKey: Data, appVersion: String, protocolClasses: [AnyClass]? = nil) {
        self.baseURL = baseURL
        key = SymmetricKey(data: hmacKey)
        self.appVersion = appVersion
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpCookieStorage = nil
        configuration.httpShouldSetCookies = false
        configuration.urlCache = nil
        configuration.urlCredentialStorage = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        configuration.httpAdditionalHeaders = [:]
        configuration.timeoutIntervalForRequest = 30
        configuration.waitsForConnectivity = false
        configuration.networkServiceType = .background
        if let protocolClasses { configuration.protocolClasses = protocolClasses }
        session = URLSession(configuration: configuration)
    }

    /// A configured host: https (or a local test server) and a key.
    public var isConfigured: Bool {
        key.bitCount > 0 && (baseURL.scheme == "https" || ["127.0.0.1", "localhost"].contains(baseURL.host() ?? ""))
    }

    public static func signature(key: SymmetricKey, path: String, time: Int, body: Data) -> String {
        let bodyHash = Data(SHA256.hash(data: body)).hexString
        return Data(HMAC<SHA256>.authenticationCode(for: Data("POST\n\(path)\n\(time)\n\(bodyHash)".utf8), using: key)).hexString
    }

    public func request(body: Data, now: Date = Date()) throws -> URLRequest {
        guard isConfigured else { throw TelemetrySendError.rejected(0) }
        let url = baseURL.appending(path: Self.path)
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalAndRemoteCacheData, timeoutInterval: 30)
        request.httpMethod = "POST"
        request.httpShouldHandleCookies = false
        let time = Int(now.timeIntervalSince1970)
        request.setValue("Soroka/\(appVersion)", forHTTPHeaderField: "User-Agent")
        request.setValue(String(time), forHTTPHeaderField: "X-Soroka-Time")
        request.setValue(Self.signature(key: key, path: url.path(percentEncoded: true), time: time, body: body),
                         forHTTPHeaderField: "X-Soroka-Auth")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        return request
    }

    public func send(_ body: Data) async throws {
        guard body.count <= TelemetryPayload.maxBytes else { throw TelemetrySendError.rejected(413) }
        let response: URLResponse
        do {
            (_, response) = try await session.data(for: try request(body: body))
        } catch let error as TelemetrySendError {
            throw error
        } catch {
            throw TelemetrySendError.retryable
        }
        guard let status = (response as? HTTPURLResponse)?.statusCode else { throw TelemetrySendError.retryable }
        switch status {
        case 200..<300: return
        case 429, 500...: throw TelemetrySendError.retryable
        default: throw TelemetrySendError.rejected(status)
        }
    }
}

extension Data {
    var hexString: String { map { String(format: "%02x", $0) }.joined() }
}
