import AppKit
import os

/// Release builds launched from outside /Applications — the DMG, ~/Downloads, an App Translocation mount (a quarantined
/// app started where it was unpacked) — offer to move themselves to /Applications and relaunch from there. TCC grants
/// and Sparkle updates need a stable location; a copy left in Downloads or a DMG would also run as a second app.
enum AppMover {
    static let applications = URL(filePath: "/Applications", directoryHint: .isDirectory)
    /// UserDefaults: the user chose "Не перемещать" with "Больше не спрашивать".
    static let suppressKey = "moveToApplicationsSuppressed"

    private static let log = Logger(subsystem: "com.grshn.soroka", category: "mover")

    /// Call first thing at launch. Returns only if the app keeps running from where it is.
    @MainActor static func offerIfNeeded() {
        #if !DEBUG
        let source = Bundle.main.bundleURL.standardizedFileURL
        guard needsMove(source), !UserDefaults.standard.bool(forKey: suppressKey) else { return }
        // Runs from App.init: `NSApp` is still nil and the menu-bar app (LSUIElement) is not activated yet, so the
        // alert would stay invisible. A regular activation policy for the alert's lifetime brings it to the front.
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.activate(ignoringOtherApps: true)
        defer { app.setActivationPolicy(.accessory) }
        let alert = offerAlert(fromDiskImage: isOnDiskImage(source))
        let response = alert.runModal()
        if alert.suppressionButton?.state == .on, response != .alertFirstButtonReturn {
            UserDefaults.standard.set(true, forKey: suppressKey)
        }
        guard response == .alertFirstButtonReturn else { return }
        let destination = applications.appending(path: source.lastPathComponent)
        do {
            try install(from: source, to: destination)
            trashOriginal(source)
            relaunch(destination)
        } catch {
            log.error("move to /Applications failed: \(error.localizedDescription, privacy: .public)")
            showManualInstructions(error)
        }
        #endif
    }

    /// The move offer. Outside `#if !DEBUG` so Debug builds also extract its strings into the String Catalog.
    @MainActor private static func offerAlert(fromDiskImage: Bool) -> NSAlert {
        let alert = NSAlert()
        alert.messageText = String(localized: "Переместить Soroka в папку «Программы»?", comment: "«Программы» is the Applications folder as Finder names it")
        alert.informativeText = fromDiskImage
            ? String(localized: "Soroka запущена с образа диска. Чтобы разрешения macOS и обновления работали, приложение должно лежать в папке «Программы».")
            : String(localized: "Soroka запущена не из папки «Программы». Чтобы разрешения macOS и обновления работали, приложение должно лежать там.")
        alert.addButton(withTitle: String(localized: "Переместить и перезапустить"))
        alert.addButton(withTitle: String(localized: "Не перемещать"))
        alert.showsSuppressionButton = true
        alert.suppressionButton?.title = String(localized: "Больше не спрашивать")
        return alert
    }

    /// Outside /Applications (translocated copies run from a random path under /private/var/folders/…/AppTranslocation).
    static func needsMove(_ url: URL) -> Bool {
        url.deletingLastPathComponent().path(percentEncoded: false) != applications.path(percentEncoded: false)
    }

    static func isOnDiskImage(_ url: URL) -> Bool {
        url.path(percentEncoded: false).hasPrefix("/Volumes/")
    }

    static func isTranslocated(_ url: URL) -> Bool {
        url.path(percentEncoded: false).contains("/AppTranslocation/")
    }

    /// Replaces an existing (older) copy: quits it if running, moves it to the Trash, copies the new bundle.
    /// No admin rights needed when the user can write to /Applications (the default for an admin user) or owns the old copy.
    @MainActor private static func install(from source: URL, to destination: URL) throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: destination.path(percentEncoded: false)) {
            quitRunningCopies(at: destination)
            try fm.trashItem(at: destination, resultingItemURL: nil)
        }
        try fm.copyItem(at: source, to: destination)
        // The user already approved this exact app at first launch (Gatekeeper, notarized); without this the copy
        // would be checked again and, from a translocated source, could be translocated once more.
        removexattr(destination.path(percentEncoded: false), "com.apple.quarantine", XATTR_NOFOLLOW)
        stripQuarantine(destination)
    }

    private static func stripQuarantine(_ bundle: URL) {
        guard let items = FileManager.default.enumerator(at: bundle, includingPropertiesForKeys: nil) else { return }
        for case let url as URL in items {
            removexattr(url.path(percentEncoded: false), "com.apple.quarantine", XATTR_NOFOLLOW)
        }
    }

    @MainActor private static func quitRunningCopies(at destination: URL) {
        let me = ProcessInfo.processInfo.processIdentifier
        let running = NSWorkspace.shared.runningApplications.filter {
            $0.bundleURL?.standardizedFileURL == destination.standardizedFileURL && $0.processIdentifier != me
        }
        for app in running { app.terminate() }
        let deadline = Date.now.addingTimeInterval(5)
        while running.contains(where: { !$0.isTerminated }), Date.now < deadline {
            RunLoop.current.run(until: .now.addingTimeInterval(0.1))
        }
        for app in running where !app.isTerminated { app.forceTerminate() }
    }

    /// A copy in Downloads (or wherever it was unpacked) goes to the Trash; the DMG stays mounted (read-only anyway).
    private static func trashOriginal(_ source: URL) {
        guard !isOnDiskImage(source) else { return }
        let original = isTranslocated(source) ? originalURL(ofTranslocated: source) : source
        guard let original, !isOnDiskImage(original), needsMove(original) else { return }
        try? FileManager.default.trashItem(at: original, resultingItemURL: nil)
    }

    /// `SecTranslocateCreateOriginalPathForURL` (Security.framework, no public header) — the path the user launched.
    private static func originalURL(ofTranslocated url: URL) -> URL? {
        typealias Fn = @convention(c) (CFURL, UnsafeMutablePointer<Unmanaged<CFError>?>?) -> Unmanaged<CFURL>?
        guard let handle = dlopen("/System/Library/Frameworks/Security.framework/Security", RTLD_LAZY),
              let symbol = dlsym(handle, "SecTranslocateCreateOriginalPathForURL")
        else { return nil }
        let fn = unsafeBitCast(symbol, to: Fn.self)
        return fn(url as CFURL, nil)?.takeRetainedValue() as URL?
    }

    /// Waits for this process to exit, then opens the installed copy.
    @MainActor private static func relaunch(_ destination: URL) {
        let pid = ProcessInfo.processInfo.processIdentifier
        let task = Process()
        task.executableURL = URL(filePath: "/bin/sh")
        task.arguments = ["-c", "while /bin/kill -0 \(pid) 2>/dev/null; do /bin/sleep 0.2; done; /usr/bin/open \"$0\"",
                          destination.path(percentEncoded: false)]
        do {
            try task.run()
        } catch {
            log.error("relaunch helper failed: \(error.localizedDescription, privacy: .public)")
            NSWorkspace.shared.open(destination)
        }
        exit(0)
    }

    @MainActor private static func showManualInstructions(_ error: Error) {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = String(localized: "Не удалось переместить Soroka")
        alert.informativeText = error.localizedDescription + "\n\n" + String(localized: """
        Закройте Soroka и перетащите её значок в папку «Программы» в Finder или на ярлык «Applications» в окне образа диска. \
        Если там уже есть старая версия, замените её. Затем откройте Soroka из папки «Программы».
        """)
        alert.addButton(withTitle: String(localized: "Открыть «Программы»"))
        alert.addButton(withTitle: String(localized: "Продолжить"))
        if alert.runModal() == .alertFirstButtonReturn {
            NSWorkspace.shared.activateFileViewerSelecting([Bundle.main.bundleURL])
            NSWorkspace.shared.open(applications)
        }
    }
}
