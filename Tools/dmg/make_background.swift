// DMG window background: 640×400 pt (+ @2x), a soft gradient, an arrow from the app to Applications and a hint.
// usage: swift Tools/dmg/make_background.swift Tools/dmg   → background.png, background@2x.png
// Tools/release.sh combines them into one HiDPI background.tiff (tiffutil). Icon centres (from the top-left):
// app (160, 190), Applications (480, 190) — keep in sync with Tools/dmg/layout.applescript.
import AppKit

let out = URL(filePath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : ".", directoryHint: .isDirectory)
let size = CGSize(width: 640, height: 400)

func render(scale: CGFloat) -> Data {
    let w = Int(size.width * scale), h = Int(size.height * scale)
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h, bitsPerSample: 8,
                               samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                               bytesPerRow: 0, bitsPerPixel: 0)!
    rep.size = size
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let bounds = CGRect(origin: .zero, size: size)
    NSGradient(colors: [NSColor(srgbRed: 0.97, green: 0.97, blue: 0.99, alpha: 1),
                        NSColor(srgbRed: 0.88, green: 0.90, blue: 0.95, alpha: 1)])!
        .draw(in: bounds, angle: -90)

    // Arrow between the icons (AppKit origin is bottom-left; icon centre y = 190 from the top).
    let y: CGFloat = size.height - 190
    let tint = NSColor(srgbRed: 0.35, green: 0.40, blue: 0.52, alpha: 0.55)
    tint.setStroke()
    let arrow = NSBezierPath()
    arrow.move(to: CGPoint(x: 250, y: y))
    arrow.line(to: CGPoint(x: 386, y: y))
    arrow.move(to: CGPoint(x: 370, y: y + 16))
    arrow.line(to: CGPoint(x: 388, y: y))
    arrow.line(to: CGPoint(x: 370, y: y - 16))
    arrow.lineWidth = 6
    arrow.lineCapStyle = .round
    arrow.lineJoinStyle = .round
    arrow.stroke()

    let style = NSMutableParagraphStyle()
    style.alignment = .center
    let title: [NSAttributedString.Key: Any] = [
        .font: NSFont.systemFont(ofSize: 17, weight: .semibold),
        .foregroundColor: NSColor(srgbRed: 0.18, green: 0.20, blue: 0.27, alpha: 1),
        .paragraphStyle: style,
    ]
    let hint: [NSAttributedString.Key: Any] = [
        .font: NSFont.systemFont(ofSize: 13),
        .foregroundColor: NSColor(srgbRed: 0.35, green: 0.38, blue: 0.46, alpha: 1),
        .paragraphStyle: style,
    ]
    NSAttributedString(string: "Перетащите Soroka в папку «Программы»", attributes: title)
        .draw(in: CGRect(x: 0, y: 70, width: size.width, height: 24))
    NSAttributedString(string: "Затем откройте её из папки «Программы»", attributes: hint)
        .draw(in: CGRect(x: 0, y: 46, width: size.width, height: 20))
    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

try render(scale: 1).write(to: out.appending(path: "background.png"))
try render(scale: 2).write(to: out.appending(path: "background@2x.png"))
print("wrote \(out.path(percentEncoded: false))background.png, background@2x.png")
