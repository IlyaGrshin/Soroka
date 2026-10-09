import AppKit
import Testing
@testable import SorokaInput

@Suite struct PasteboardTests {
    /// The ⌘V fallback item carries the text plus the nspasteboard.org transient/concealed markers, and they survive
    /// a round trip through a pasteboard (a private one: the test never touches the user's clipboard).
    @Test func pasteboardItemIsTransientAndConcealed() throws {
        let pasteboard = NSPasteboard(name: NSPasteboard.Name("com.grshn.soroka.test.\(UUID().uuidString)"))
        defer { pasteboard.releaseGlobally() }
        pasteboard.clearContents()
        #expect(pasteboard.writeObjects([TextInserter.transientItem("привет, мир")]))
        let item = try #require(pasteboard.pasteboardItems?.first)
        #expect(item.string(forType: .string) == "привет, мир")
        #expect(item.types.contains(TextInserter.transientType))
        #expect(item.types.contains(TextInserter.concealedType))
        #expect(TextInserter.transientType.rawValue == "org.nspasteboard.TransientType")
        #expect(TextInserter.concealedType.rawValue == "org.nspasteboard.ConcealedType")
    }

    /// A promised item hands over the text on the first read and reports it; without a read, `read` times out.
    @Test func promiseReportsTheRead() async throws {
        let pasteboard = NSPasteboard(name: NSPasteboard.Name("com.grshn.soroka.test.\(UUID().uuidString)"))
        defer { pasteboard.releaseGlobally() }
        let promise = PastePromise("привет")
        pasteboard.clearContents()
        #expect(pasteboard.writeObjects([TextInserter.transientItem("привет", promise: promise)]))
        let item = try #require(pasteboard.pasteboardItems?.first)
        #expect(item.types.contains(TextInserter.concealedType))
        #expect(item.string(forType: .string) == "привет")
        #expect(await promise.read(timeout: .seconds(1)))
        #expect(promise.readMilliseconds != nil)

        let unread = PastePromise("x")
        #expect(await unread.read(timeout: .milliseconds(20)) == false)
        #expect(unread.readMilliseconds == nil)
    }
}
