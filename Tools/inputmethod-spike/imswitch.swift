// Input source switching for Soroka Dev's experiment, run as a separate non-GUI process: a GUI app's
// TISSelectInputSource changes its own input context, a plain process's changes the frontmost app's.
//   imswitch on   → prints the previous source ID; enables (private fast path) and selects the input method,
//                   re-selecting until it connects (≤ 3 times, 60 ms apart)
//   imswitch off <previous source ID> → selects it back and disables the input method
import Carbon
import Foundation

let imeID = "com.grshn.inputmethod.SorokaSpike"
func src(_ id: String) -> TISInputSource? {
    (TISCreateInputSourceList([kTISPropertyInputSourceID as String: id] as CFDictionary, true)?.takeRetainedValue() as? [TISInputSource])?.first
}
func id(_ s: TISInputSource) -> String {
    Unmanaged<CFString>.fromOpaque(TISGetInputSourceProperty(s, kTISPropertyInputSourceID)).takeUnretainedValue() as String
}
guard let ime = src(imeID) else { print("error not-installed"); exit(1) }
let args = CommandLine.arguments.dropFirst()
switch args.first {
case "on":
    var current = TISCopyCurrentKeyboardInputSource().takeRetainedValue()
    if id(current) == imeID { current = TISCopyCurrentKeyboardLayoutInputSource().takeRetainedValue() }
    print("previous \(id(current))")
    var connected = false
    let center = DistributedNotificationCenter.default()
    let token = center.addObserver(forName: .init("com.grshn.spike.activated"), object: nil, queue: nil) { _ in connected = true }
    typealias EnableWithOptions = @convention(c) (TISInputSource, UInt32) -> OSStatus
    if let p = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "TISEnableInputSourceWithOptions") {
        _ = unsafeBitCast(p, to: EnableWithOptions.self)(ime, 0x2)
    } else {
        TISEnableInputSource(ime)
    }
    let t0 = Date()
    // Let the enabling reach the apps before selecting: a selection that arrives first is ignored.
    let pause = Double(ProcessInfo.processInfo.environment["IMSWITCH_PAUSE_MS"] ?? "0") ?? 0
    if pause > 0 { RunLoop.main.run(until: Date().addingTimeInterval(pause / 1000)) }
    var status = TISSelectInputSource(ime)
    while status != noErr, Date().timeIntervalSince(t0) < 0.3 {
        RunLoop.main.run(until: Date().addingTimeInterval(0.002)); status = TISSelectInputSource(ime)
    }
    var kicks = 0, selected = Date()
    while !connected {
        RunLoop.main.run(until: Date().addingTimeInterval(0.002))
        if !connected, Date().timeIntervalSince(selected) > 0.06 {
            guard kicks < 3 else { break }
            kicks += 1
            TISSelectInputSource(current); TISSelectInputSource(ime); selected = Date()
        }
    }
    center.removeObserver(token)
    print("\(connected ? "connected" : "not-connected") \(Int(Date().timeIntervalSince(t0) * 1000)) ms kicks \(kicks)")
case "off":
    if let previous = args.dropFirst().first.flatMap(src) { TISSelectInputSource(previous) }
    TISDisableInputSource(ime)
    print("off")
default:
    print("usage: imswitch on | off <previous source ID>")
}
