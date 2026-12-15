// Spike driver: register / enable / select the input method, insert text through it, switch back.
// Usage: driver register <app path> | enable | list | dictate [--delay s] [--mark] <text> | disable
import AppKit
import Carbon
import Foundation

let imeID = "com.grshn.inputmethod.SorokaSpike"
let center = DistributedNotificationCenter.default()

func sources(_ id: String? = nil, all: Bool = true) -> [TISInputSource] {
    let props = id.map { [kTISPropertyInputSourceID as String: $0] as CFDictionary }
    return (TISCreateInputSourceList(props, all)?.takeRetainedValue() as? [TISInputSource]) ?? []
}
func prop(_ s: TISInputSource, _ key: CFString) -> Any? {
    TISGetInputSourceProperty(s, key).map { Unmanaged<AnyObject>.fromOpaque($0).takeUnretainedValue() }
}
func describe(_ s: TISInputSource) -> String {
    let id = prop(s, kTISPropertyInputSourceID) as? String ?? "?"
    let enabled = (prop(s, kTISPropertyInputSourceIsEnabled) as? Bool) ?? false
    let selectable = (prop(s, kTISPropertyInputSourceIsSelectCapable) as? Bool) ?? false
    let type = prop(s, kTISPropertyInputSourceType) as? String ?? "?"
    let selected = (prop(s, kTISPropertyInputSourceIsSelected) as? Bool) ?? false
    return "\(id) type=\(type) enabled=\(enabled) selectable=\(selectable) selected=\(selected)"
}
func front() -> String { NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "" }
func ms(_ t: DispatchTime) -> String { String(format: "%.0f ms", Double(DispatchTime.now().uptimeNanoseconds - t.uptimeNanoseconds) / 1e6) }

/// Waits for a distributed notification on the main run loop.
func wait(for name: String, timeout: TimeInterval, after action: () -> Void) -> Notification? {
    var got: Notification?
    let token = center.addObserver(forName: .init(name), object: nil, queue: nil) { got = $0 }
    action()
    let deadline = Date().addingTimeInterval(timeout)
    while got == nil, Date() < deadline { RunLoop.main.run(until: Date().addingTimeInterval(0.01)) }
    center.removeObserver(token)
    return got
}

var args = Array(CommandLine.arguments.dropFirst())
let cmd = args.isEmpty ? "list" : args.removeFirst()
switch cmd {
case "register":
    let url = URL(fileURLWithPath: args.first ?? "") as CFURL
    print("TISRegisterInputSource:", TISRegisterInputSource(url))
    sources(imeID).forEach { print(describe($0)) }
case "enable":
    guard let s = sources(imeID).first else { print("not registered"); exit(1) }
    print("TISEnableInputSource:", TISEnableInputSource(s))
    print(describe(s))
case "disable":
    sources(imeID).forEach { print("TISDisableInputSource:", TISDisableInputSource($0)) }
case "list":
    sources(imeID).forEach { print(describe($0)) }
    print("current:", describe(TISCopyCurrentKeyboardInputSource().takeRetainedValue()))
case "dictate":
    var delay = 3.0, mark = false, selectFirst = false, activationWait = 2.0
    while let a = args.first, a.hasPrefix("--") {
        args.removeFirst()
        if a == "--delay", let v = args.first.flatMap(Double.init) { args.removeFirst(); delay = v }
        if a == "--mark" { mark = true }
        if a == "--select-first" { selectFirst = true }
        if a == "--wait", let v = args.first.flatMap(Double.init) { args.removeFirst(); activationWait = v }
    }
    let text = args.joined(separator: " ")
    guard let ime = sources(imeID).first else { print("not registered"); exit(1) }
    let previous = TISCopyCurrentKeyboardInputSource().takeRetainedValue()
    print("previous:", prop(previous, kTISPropertyInputSourceID) as? String ?? "?")
    let t0 = DispatchTime.now()
    let activated: Notification?
    if selectFirst {
        // Input source switched first, then the user focuses the field: does a focus change connect the client?
        activated = wait(for: "com.grshn.spike.activated", timeout: delay + 2) {
            print("TISSelectInputSource:", TISSelectInputSource(ime))
            print("now click into a text field (\(delay) s)…")
        }
    } else {
        print("click into a text field, inserting in \(delay) s…")
        Thread.sleep(forTimeInterval: delay)
        activated = wait(for: "com.grshn.spike.activated", timeout: activationWait) {
            print("TISSelectInputSource:", TISSelectInputSource(ime), "waiting \(activationWait) s for the client…")
        }
    }
    print("activated:", activated.map { "\($0.object ?? "?") after \(ms(t0))" } ?? "TIMEOUT \(ms(t0))")
    if mark {
        let r = wait(for: "com.grshn.spike.reply", timeout: 2) {
            center.postNotificationName(.init("com.grshn.spike.command"), object: nil,
                                        userInfo: ["op": "mark", "text": text, "front": front()], deliverImmediately: true)
        }
        print("mark:", r?.userInfo ?? ["": "TIMEOUT"])
        Thread.sleep(forTimeInterval: 1.5) // look at the marked (underlined) text
    }
    let t1 = DispatchTime.now()
    let r = wait(for: "com.grshn.spike.reply", timeout: 2) {
        center.postNotificationName(.init("com.grshn.spike.command"), object: nil,
                                    userInfo: ["op": "insert", "text": text, "front": front()], deliverImmediately: true)
    }
    print("insert:", r?.userInfo ?? ["": "TIMEOUT"], "in \(ms(t1))")
    print("keyboard during:", describe(TISCopyCurrentKeyboardInputSource().takeRetainedValue()))
    let t2 = DispatchTime.now()
    if (prop(ime, kTISPropertyInputSourceType) as? String) == (kTISTypeCharacterPalette as String) {
        print("palette TISDeselectInputSource:", TISDeselectInputSource(ime), "in \(ms(t2))")
    } else {
        print("restore TISSelectInputSource:", TISSelectInputSource(previous), "in \(ms(t2))")
    }
    print("current:", describe(TISCopyCurrentKeyboardInputSource().takeRetainedValue()))
default:
    print("unknown command")
}
