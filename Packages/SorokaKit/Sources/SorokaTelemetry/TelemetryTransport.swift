import CryptoKit
import Foundation
import SorokaNest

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

/// POST `<SorokaModelsURL>/t/v1` (the soroka-nest Worker), signed like the model downloads (`NestSigner`, SorokaNest)
/// plus the body hash: `X-Soroka-Auth` = hex HMAC-SHA256(key, "POST\n/t/v1\n<time>\n<hex SHA-256 of the body>"). Headers:
/// `User-Agent: Soroka/<version>`, `X-Soroka-Time`, `X-Soroka-Auth`, `Content-Type`; ephemeral session, no cookies,
/// caches or credentials. The key only keeps random traffic off the endpoint (it ships inside the app).
public struct NestTelemetryTransport: TelemetryTransport {
    public static let path = "t/v1"

    let signer: NestSigner
    let session: URLSession

    /// `protocolClasses`: URLProtocol stubs for tests.
    public init(baseURL: URL, hmacKey: Data, appVersion: String, protocolClasses: [AnyClass]? = nil) {
        signer = NestSigner(baseURL: baseURL, hmacKey: hmacKey, appVersion: appVersion)
        let configuration = URLSessionConfiguration.nest(timeout: 30, protocolClasses: protocolClasses)
        configuration.urlCredentialStorage = nil
        configuration.networkServiceType = .background
        session = URLSession(configuration: configuration)
    }

    /// A configured host: https (or a local test server) and a key.
    public var isConfigured: Bool { signer.hasKey && signer.isAllowedHost }

    public func request(body: Data, now: Date = Date()) throws -> URLRequest {
        guard isConfigured else { throw TelemetrySendError.rejected(0) }
        let url = signer.baseURL.appending(path: Self.path)
        var request = signer.signedRequest(url, method: "POST", timeout: 30, bodySHA256: SHA256.hash(data: body).hex,
                                           now: now)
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
