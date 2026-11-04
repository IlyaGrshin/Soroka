import CryptoKit
import Foundation
import Synchronization
import Testing
@testable import SorokaTelemetry

private let uploads = Mutex<[(URLRequest, Data)]>([])

/// The Worker's answers: 201 with a code, or the status the test asks for in `X-Test-Status`.
private final class SupportProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { request.url?.host() == "support.test" }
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
        uploads.withLock { $0.append((request, body)) }
        let status = request.value(forHTTPHeaderField: "X-Test-Status").flatMap(Int.init) ?? 201
        let response = HTTPURLResponse(url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: [:])!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(#"{"code":"7F3K-Q9WD"}"#.utf8))
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

@Suite(.serialized) struct SupportReportUploadTests {
    private static let key = Data(repeating: 9, count: 32)
    private static let upload = SupportReportUpload(baseURL: URL(string: "https://support.test")!, hmacKey: key,
                                                    appVersion: "0.2.11", protocolClasses: [SupportProtocol.self])

    @Test func signsTheReportLikeTheWorkerAndReturnsItsCode() async throws {
        let text = "# Soroka 0.2.11 support report\n\n## Note\nНе вставляет\n"
        #expect(try await Self.upload.send(text) == "7F3K-Q9WD")
        let (request, body) = try #require(uploads.withLock { $0.last })
        #expect(request.httpMethod == "POST")
        #expect(request.url?.path() == "/support/v1")
        #expect(body == Data(text.utf8))
        #expect(request.value(forHTTPHeaderField: "User-Agent") == "Soroka/0.2.11")
        #expect(request.value(forHTTPHeaderField: "Content-Type") == "text/plain; charset=utf-8")
        let time = try #require(request.value(forHTTPHeaderField: "X-Soroka-Time").flatMap(Int.init))
        // Independent recomputation: HMAC(key, "POST\n/support/v1\n<time>\n<sha256(body) hex>").
        let bodyHash = SHA256.hash(data: body).map { String(format: "%02x", $0) }.joined()
        let mac = HMAC<SHA256>.authenticationCode(for: Data("POST\n/support/v1\n\(time)\n\(bodyHash)".utf8),
                                                  using: SymmetricKey(data: Self.key))
        #expect(request.value(forHTTPHeaderField: "X-Soroka-Auth") == Data(mac).map { String(format: "%02x", $0) }.joined())
    }

    @Test func refusalsAndUnconfiguredHosts() async {
        let none = SupportReportUpload(baseURL: URL(string: "about:blank")!, hmacKey: Data(), appVersion: "1")
        #expect(!none.isConfigured)
        await #expect(throws: SupportUploadError.rejected(0)) { try await none.send("# Soroka") }
        await #expect(throws: SupportUploadError.rejected(413)) {
            try await Self.upload.send(String(repeating: "x", count: SupportReportUpload.maxBytes + 1))
        }
    }
}
