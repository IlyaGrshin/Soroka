import CoreGraphics
import Testing
@testable import SorokaInput

@Suite struct CaretGeometryTests {
    @Test func fieldBoundsOnlyForTheCaretsField() {
        let field = CGRect(x: 100, y: 100, width: 400, height: 200)
        #expect(CaretGeometry.fieldBounds(frame: field, caret: CGRect(x: 300, y: 150, width: 0, height: 18)) == field)
        // A button-sized element, or a frame the caret is nowhere near (a stale or wrong element), is ignored.
        #expect(CaretGeometry.fieldBounds(frame: CGRect(x: 100, y: 100, width: 80, height: 22),
                                          caret: CGRect(x: 120, y: 102, width: 0, height: 18)) == nil)
        #expect(CaretGeometry.fieldBounds(frame: field, caret: CGRect(x: 900, y: 150, width: 0, height: 18)) == nil)
        #expect(CaretGeometry.fieldBounds(frame: field, caret: CGRect(x: 300, y: 600, width: 0, height: 18)) == nil)
    }

    // Primary 1512×982 (MacBook), a secondary 2560×1440 to its left and slightly above (Quartz coordinates).
    let primary = CGRect(x: 0, y: 0, width: 1512, height: 982)
    let left = CGRect(x: -2560, y: -300, width: 2560, height: 1440)
    var displays: [CGRect] { [primary, left] }

    @Test func quartzToAppKitOnPrimary() {
        let ax = CGRect(x: 100, y: 200, width: 0, height: 16)
        let appKit = CaretGeometry.appKitRect(fromQuartz: ax, primaryHeight: 982)
        #expect(appKit == CGRect(x: 100, y: 982 - 216, width: 0, height: 16))
        #expect(CaretGeometry.quartzRect(fromAppKit: appKit, primaryHeight: 982) == ax)
    }

    @Test func quartzToAppKitOnSecondaryAboveAndLeft() {
        // A caret near the top of the left display: negative Quartz y → AppKit y above the primary's top.
        let ax = CGRect(x: -2000, y: -250, width: 0, height: 20)
        let appKit = CaretGeometry.appKitRect(fromQuartz: ax, primaryHeight: 982)
        #expect(appKit.minX == -2000)
        #expect(appKit.minY == 1212) // 982 + 250 - 20
    }

    @Test func acceptsZeroWidthCaret() {
        let rect = CGRect(x: 348, y: 290, width: 0, height: 16)
        #expect(CaretGeometry.caret(fromQuartz: rect, displays: displays) == rect)
    }

    @Test func rejectsGarbage() {
        // Chromium contenteditable answers AXBoundsForRange with (0, screenHeight, 0, 0).
        #expect(CaretGeometry.caret(fromQuartz: CGRect(x: 0, y: 1112, width: 0, height: 0), displays: displays) == nil)
        #expect(CaretGeometry.caret(fromQuartz: .zero, displays: displays) == nil)
        #expect(CaretGeometry.caret(fromQuartz: CGRect(x: CGFloat.nan, y: 0, width: 0, height: 16), displays: displays) == nil)
        // Whole editor, not a caret.
        #expect(CaretGeometry.caret(fromQuartz: CGRect(x: 0, y: 74, width: 1710, height: 960), displays: displays) == nil)
        // Line-wide answer (VS Code's hidden input): x is not the insertion point.
        #expect(CaretGeometry.caret(fromQuartz: CGRect(x: 119, y: 190, width: 1445, height: 18), displays: displays) == nil)
        // Off every display.
        #expect(CaretGeometry.caret(fromQuartz: CGRect(x: 5000, y: 100, width: 0, height: 16), displays: displays) == nil)
    }

    @Test func acceptsCaretOnSecondaryDisplay() {
        let rect = CGRect(x: -1200, y: 400, width: 1, height: 18)
        #expect(CaretGeometry.caret(fromQuartz: rect, displays: displays) == CGRect(x: -1200, y: 400, width: 0, height: 18))
    }

    @Test func rejectsCaretFarOutsideFocusedElement() {
        let element = CGRect(x: 100, y: 100, width: 300, height: 40)
        #expect(CaretGeometry.caret(fromQuartz: CGRect(x: 120, y: 110, width: 0, height: 16), displays: displays, element: element) != nil)
        #expect(CaretGeometry.caret(fromQuartz: CGRect(x: 900, y: 600, width: 0, height: 16), displays: displays, element: element) == nil)
    }

    @Test func characterNeighbours() {
        let char = CGRect(x: 267, y: 404, width: 8, height: 21)
        #expect(CaretGeometry.caret(afterCharacter: char) == CGRect(x: 275, y: 404, width: 0, height: 21))
        #expect(CaretGeometry.caret(beforeCharacter: char) == CGRect(x: 267, y: 404, width: 0, height: 21))
    }

    @Test func crossCheckCatchesOneLineOff() {
        // TextEdit (macOS 27): zero-length range one line (13 pt) too high; the character rect is right.
        let zero = CGRect(x: 192, y: 106, width: 0, height: 13)
        let fromChar = CGRect(x: 192, y: 119, width: 0, height: 13)
        #expect(!CaretGeometry.agree(zero, fromChar))
        #expect(CaretGeometry.agree(CGRect(x: 198.6, y: 119, width: 0, height: 13), CGRect(x: 198.62, y: 119.5, width: 0, height: 13)))
    }

    @Test func leadingEdgeOfElement() {
        // Single-line field: vertically centered.
        let field = CGRect(x: 650, y: 652, width: 1038, height: 39)
        let caret = CaretGeometry.caret(atLeadingEdgeOf: field)
        #expect(caret == CGRect(x: 656, y: 662.5, width: 0, height: 18)) // midY - 9
        // Tall editor: first line.
        let editor = CGRect(x: 0, y: 100, width: 800, height: 600)
        #expect(CaretGeometry.caret(atLeadingEdgeOf: editor)?.minY == 106)
        #expect(CaretGeometry.caret(atLeadingEdgeOf: CGRect(x: 0, y: 0, width: 1, height: 1)) == nil)
    }

    @Test func pixelAlignment() {
        let aligned = CaretGeometry.pixelAligned(CGRect(x: 10.3, y: 20.8, width: 3.1, height: 15.6), scale: 2)
        #expect(aligned == CGRect(x: 10.5, y: 21, width: 3, height: 15.5))
    }

    @Test func displayLookup() {
        #expect(CaretGeometry.display(for: CGPoint(x: -10, y: 10), in: displays) == left)
        #expect(CaretGeometry.display(for: CGPoint(x: 1600, y: 10), in: displays) == primary)
    }

    @Test func textRunMapping() {
        // Caret at the end of a single run.
        #expect(CaretGeometry.textRun(containing: 21, in: "Contenteditable текст", runs: ["Contenteditable текст"])! == (0, 21))
        // Two paragraphs separated by a block break that belongs to no run.
        let text = "Привет\nмир"
        #expect(CaretGeometry.textRun(containing: 3, in: text, runs: ["Привет", "мир"])! == (0, 3))
        #expect(CaretGeometry.textRun(containing: 6, in: text, runs: ["Привет", "мир"])! == (0, 6))
        #expect(CaretGeometry.textRun(containing: 8, in: text, runs: ["Привет", "мир"])! == (1, 1))
        // Adjacent inline runs (bold span): the boundary stays with the run it ends.
        #expect(CaretGeometry.textRun(containing: 5, in: "Hello world", runs: ["Hello", " world"])! == (0, 5))
        // Repeated words resolve left to right.
        #expect(CaretGeometry.textRun(containing: 7, in: "да да да", runs: ["да ", "да ", "да"])! == (2, 1))
        // UTF-16 offsets (emoji is two code units).
        #expect(CaretGeometry.textRun(containing: 3, in: "😀ab", runs: ["😀ab"])! == (0, 3))
        // Gap / mismatch.
        #expect(CaretGeometry.textRun(containing: 3, in: "ab\n\ncd", runs: ["ab", "cd"]) == nil)
        #expect(CaretGeometry.textRun(containing: 1, in: "abc", runs: ["xyz"]) == nil)
    }
}

@Suite struct OverlayLayoutTests {
    let screen = CGRect(x: 0, y: 0, width: 1512, height: 950)

    @Test func caretShapeIsCentered() {
        let shape = OverlayLayout.caretShape(caret: CGRect(x: 100, y: 50, width: 0, height: 16))
        #expect(shape.midX == 100)
        #expect(shape.midY == 58)
        #expect(shape.width == 3.5)
    }

    @Test func bubbleStartsAtCaret() {
        let caret = CGRect(x: 300, y: 200, width: 0, height: 18)
        let bubble = OverlayLayout.bubble(caret: caret, content: CGSize(width: 120, height: 20), firstLineHeight: 20, bounds: screen)
        #expect(bubble.minX == 300 - 1.75) // the glowing caret's left edge: the text before the caret stays visible
        #expect(bubble.minY + 6 + 10 == caret.midY) // first line centered on the caret line
        #expect(bubble.size == CGSize(width: 140, height: 32))
    }

    @Test func bubbleWithoutRoomDropsBelowTheLine() {
        let nearRight = CGRect(x: 1480, y: 200, width: 0, height: 18)
        let bubble = OverlayLayout.bubble(caret: nearRight, content: CGSize(width: 300, height: 20), firstLineHeight: 20, bounds: screen)
        #expect(bubble.minY == nearRight.maxY + 4) // under the caret's line, not over the text before the caret
        #expect(bubble.maxX == screen.maxX - 8)
        // With room to the right it stays on the line.
        let roomy = OverlayLayout.bubble(caret: CGRect(x: 300, y: 200, width: 0, height: 18), content: CGSize(width: 300, height: 20),
                                         firstLineHeight: 20, bounds: screen)
        #expect(roomy.minY < 209)
        // A text column: the dropped bubble starts a new line at its leading edge.
        var column = OverlayLayout.Metrics()
        column.dropsToLeadingEdge = true
        let dropped = OverlayLayout.bubble(caret: nearRight, content: CGSize(width: 300, height: 20), firstLineHeight: 20,
                                           bounds: screen, metrics: column)
        #expect(dropped.minX == screen.minX + 8)
    }

    @Test func placementIsDecidedOnceForThePhrase() {
        // Room on the line: the text wraps to it, the bubble never leaves the caret's line.
        let inline = OverlayLayout.placement(caret: CGRect(x: 1300, y: 200, width: 0, height: 18), bounds: screen)
        #expect(!inline.dropped)
        #expect(inline.maxTextWidth == screen.maxX - 8 - (1300 - 1.75) - 20)
        let wide = OverlayLayout.bubble(caret: CGRect(x: 1300, y: 200, width: 0, height: 18), content: CGSize(width: inline.maxTextWidth, height: 60),
                                        firstLineHeight: 20, bounds: screen, dropped: false)
        #expect(abs(wide.minX - (1300 - 1.75)) < 1) // at the caret (the width is rounded up to whole points)
        // Too little room: below the line from the start, even for a short first word.
        let tight = OverlayLayout.placement(caret: CGRect(x: 1500, y: 200, width: 0, height: 18), bounds: screen)
        #expect(tight.dropped)
        let low = OverlayLayout.bubble(caret: CGRect(x: 1500, y: 200, width: 0, height: 18), content: CGSize(width: 30, height: 20),
                                       firstLineHeight: 20, bounds: screen, dropped: true)
        #expect(abs(low.minY - 222) < 0.01)
    }

    @Test func bubbleStaysOnScreen() {
        let nearRight = CGRect(x: 1480, y: 200, width: 0, height: 18)
        let bubble = OverlayLayout.bubble(caret: nearRight, content: CGSize(width: 300, height: 40), firstLineHeight: 20, bounds: screen)
        #expect(bubble.maxX <= screen.maxX - 8)
        let nearBottom = CGRect(x: 100, y: 940, width: 0, height: 18)
        let low = OverlayLayout.bubble(caret: nearBottom, content: CGSize(width: 300, height: 80), firstLineHeight: 20, bounds: screen)
        #expect(low.maxY <= screen.maxY - 8)
    }

    @Test func cornerRadii() {
        let caret = CGRect(x: 0, y: 0, width: 3.5, height: 16)
        #expect(OverlayLayout.cornerRadius(for: caret, lineHeight: 20) == 1.75)
        let pill = CGRect(x: 0, y: 0, width: 200, height: 32)
        #expect(OverlayLayout.cornerRadius(for: pill, lineHeight: 20) == 16)
        let block = CGRect(x: 0, y: 0, width: 420, height: 92)
        #expect(OverlayLayout.cornerRadius(for: block, lineHeight: 20) == 14)
    }

    @Test func reanchor() {
        let container = CGRect(x: 0, y: 0, width: 1000, height: 400)
        #expect(!OverlayLayout.needsReanchor(CGRect(x: 100, y: 100, width: 200, height: 40), in: container, margin: 40))
        #expect(OverlayLayout.needsReanchor(CGRect(x: 900, y: 100, width: 200, height: 40), in: container, margin: 40))
    }
}

@Suite struct CaretLocatorTests {
    @Test func methodPrecision() {
        #expect(CaretMethod.boundsForRange.isPrecise)
        #expect(CaretMethod.textRunBounds.isPrecise)
        #expect(!CaretMethod.focusedElement.isPrecise)
        #expect(!CaretMethod.mouse.isPrecise)
    }

    @Test func appKindDetection() {
        #expect(CaretLocator.kind(bundleURL: nil, bundleID: "com.apple.TextEdit") == .apple)
        #expect(CaretLocator.kind(bundleURL: nil, bundleID: "org.example") == .other)
    }
}
