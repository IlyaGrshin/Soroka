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
}
