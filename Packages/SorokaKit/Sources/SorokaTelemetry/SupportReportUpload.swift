import CryptoKit
import Foundation
import SorokaNest

public enum SupportUploadError: Error, Sendable, Equatable {
    /// Offline, timeout, 5xx, 429: the user can send again.
    case retryable
    /// The host refused the report (4xx) or this build has no host.
    case rejected(Int)
}

/// Settings → Ещё → «Отчёт для поддержки» → «Отправить…»: POST `<SorokaModelsURL>/support/v1` (the soroka-nest
/// Worker, `Tools/cloudflare/nest-worker/src/support.js`), only when the user presses «Отправить». Signed like the
/// metrics: `X-Soroka-Auth` = hex HMAC-SHA256(key, "POST\n/support/v1\n<time>\n<hex SHA-256 of the body>"); ephemeral
/// session, no cookies, caches or credentials. The body is `SupportReport.text()` as UTF-8; the answer is the code
/// the user names when writing to the developer.
public struct SupportReportUpload: Sendable {
    public static let path = "support/v1"
    /// The Worker's `MAX_BODY`.
    public static let maxBytes = 4 * 1024 * 1024

    let signer: NestSigner
    let session: URLSession

    /// `protocolClasses`: URLProtocol stubs for tests.
    public init(baseURL: URL, hmacKey: Data, appVersion: String, protocolClasses: [AnyClass]? = nil) {
        signer = NestSigner(baseURL: baseURL, hmacKey: hmacKey, appVersion: appVersion)
        let configuration = URLSessionConfiguration.nest(timeout: 60, protocolClasses: protocolClasses)
        configuration.urlCredentialStorage = nil
        session = URLSession(configuration: configuration)
    }

    /// A configured host: https (or a local test server) and a key.
    public var isConfigured: Bool { signer.hasKey && signer.isAllowedHost }

    public func request(body: Data, now: Date = Date()) throws -> URLRequest {
        guard isConfigured else { throw SupportUploadError.rejected(0) }
        var request = signer.signedRequest(signer.baseURL.appending(path: Self.path), method: "POST", timeout: 60,
                                           bodySHA256: SHA256.hash(data: body).hex, now: now)
        request.setValue("text/plain; charset=utf-8", forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        return request
    }

    /// The report's code (`7F3K-Q9WD`).
    public func send(_ text: String) async throws -> String {
        let body = Data(text.utf8)
        guard body.count <= Self.maxBytes else { throw SupportUploadError.rejected(413) }
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: try request(body: body))
        } catch let error as SupportUploadError {
            throw error
        } catch {
            throw SupportUploadError.retryable
        }
        guard let status = (response as? HTTPURLResponse)?.statusCode else { throw SupportUploadError.retryable }
        switch status {
        case 200..<300:
            struct Answer: Decodable { let code: String }
            guard let code = try? JSONDecoder().decode(Answer.self, from: data).code else {
                throw SupportUploadError.retryable
            }
            return code
        case 429, 500...: throw SupportUploadError.retryable
        default: throw SupportUploadError.rejected(status)
        }
    }
}
