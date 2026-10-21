import CoreGraphics
import Testing
@testable import SorokaInput

/// The overlay's outline: a rounded rect or a staircase of text lines, always the same path structure.
@Suite struct OverlayShapeTests {
    /// Path elements in order (the structure a path animation needs to match).
    static func elements(_ path: CGPath) -> [CGPathElementType] {
        var types: [CGPathElementType] = []
        path.applyWithBlock { types.append($0.pointee.type) }
        return types
    }

    @Test func everyOutlineHasTheSameStructure() {
        let single = OverlayShape(rect: CGRect(x: 10, y: 10, width: 100, height: 30), radius: 15)
        let caret = OverlayShape(rect: CGRect(x: 10, y: 10, width: 3.5, height: 18), radius: 1.75)
        let staircase = OverlayShape(lines: [CGRect(x: 200, y: 10, width: 200, height: 32), CGRect(x: 0, y: 42, width: 260, height: 32),
                                             CGRect(x: 0, y: 74, width: 120, height: 32)], radius: 14, lineRadius: 16)
        let shapes = [single, caret, staircase]
        let structure = Self.elements(single.path())
        #expect(structure.count == 1 + 24 + 1)
        for shape in shapes { #expect(Self.elements(shape.path()) == structure) }
    }

    @Test func outlineFollowsTheLines() {
        let lines = [CGRect(x: 200, y: 10, width: 200, height: 32), CGRect(x: 0, y: 42, width: 120, height: 32)]
        let shape = OverlayShape(lines: lines, radius: 14, lineRadius: 16)
        #expect(shape.bounds == CGRect(x: 0, y: 10, width: 400, height: 64))
        let path = shape.path()
        // Inside each line, outside the empty corners of the staircase.
        #expect(path.contains(CGPoint(x: 300, y: 25)))
        #expect(path.contains(CGPoint(x: 60, y: 58)))
        #expect(!path.contains(CGPoint(x: 60, y: 20))) // left of the first line (the text before the caret)
        #expect(!path.contains(CGPoint(x: 300, y: 66))) // right of the last line
    }

    @Test func linesMergeOnlyUnderEachOther() {
        let head = CGRect(x: 200, y: 10, width: 200, height: 32)
        // A tail reaching well under the first line: one staircase, the second piece a point.
        let merged = OverlayOutline(lines: [head, CGRect(x: 0, y: 42, width: 300, height: 32)], radius: 14, lineRadius: 16)
        #expect(merged.second.bounds.size == .zero)
        #expect(merged.path().contains(CGPoint(x: 250, y: 44)))
        // «internet» alone below, ending left of «No»: two shapes, no empty stretch joining them.
        let apart = OverlayOutline(lines: [head, CGRect(x: 0, y: 42, width: 120, height: 32)], radius: 14, lineRadius: 16)
        #expect(apart.second.bounds == CGRect(x: 0, y: 42, width: 120, height: 32))
        #expect(!apart.path().contains(CGPoint(x: 160, y: 58)))
        // The same structure either way: merging animates.
        #expect(Self.elements(merged.path()) == Self.elements(apart.path()))
        #expect(Self.elements(merged.path()) == Self.elements(OverlayOutline(rect: head, radius: 16).path()))
    }

    @Test func shortLastLineUnderFullLinesKeepsItsLength() {
        // «No» after the caret, a full line, «models»: the last line ends where its text does.
        let lines = [CGRect(x: 300, y: 10, width: 60, height: 32), CGRect(x: 0, y: 42, width: 380, height: 32),
                     CGRect(x: 0, y: 74, width: 80, height: 32)]
        #expect(OverlayShape(lines: lines, radius: 14, lineRadius: 16).bottom.maxX == CGFloat(80))
    }

    @Test func secondLineFlowsOutOfTheFirstLinesCorner() {
        let head = CGRect(x: 200, y: 10, width: 200, height: 32)
        let one = OverlayShape(lines: [head], radius: 14, lineRadius: 16)
        #expect(one.bottom == CGRect(x: 200, y: 42, width: 0, height: 0)) // the caret's bottom corner
        #expect(one.path().contains(CGPoint(x: 300, y: 26)))
        let two = OverlayShape(lines: [head, CGRect(x: 0, y: 42, width: 300, height: 32)], radius: 14, lineRadius: 16)
        #expect(Self.elements(one.path()) == Self.elements(two.path()))
    }

    @Test func nearlyEqualEdgesSnap() {
        let lines = [CGRect(x: 0, y: 0, width: 300, height: 32), CGRect(x: 0, y: 32, width: 292, height: 32)]
        let snapped = OverlayShape.snapped(lines, within: 14)
        #expect(snapped[1].maxX == 300) // an 8 pt step would be a hairline S: one straight edge instead
        let apart = OverlayShape.snapped([lines[0], CGRect(x: 0, y: 32, width: 120, height: 32)], within: 14)
        #expect(apart[1].maxX == 120)
    }

    @Test func coincidentCornersLeaveNoStub() {
        // One line: the blocks below are a point at its bottom-left corner; the outline must not reach that sharp
        // corner (a hairline stub in the stroke), only round past it.
        let one = OverlayShape(lines: [CGRect(x: 100, y: 0, width: 200, height: 32)], radius: 14, lineRadius: 16)
        var points: [CGPoint] = []
        one.path().applyWithBlock { element in
            let e = element.pointee
            let count = e.type == .addCurveToPoint ? 3 : e.type == .closeSubpath ? 0 : 1
            for i in 0..<count { points.append(e.points[i]) }
        }
        #expect(!points.contains(CGPoint(x: 100, y: 32)))
    }

    @Test func singleLineIsARoundedRect() {
        let rect = CGRect(x: 10, y: 10, width: 100, height: 30)
        let path = OverlayShape(rect: rect, radius: 15).path()
        #expect(path.boundingBoxOfPath.insetBy(dx: -0.01, dy: -0.01).contains(rect))
        #expect(path.contains(CGPoint(x: 60, y: 25)))
        #expect(!path.contains(CGPoint(x: 11, y: 11))) // the rounded corner
    }

}
