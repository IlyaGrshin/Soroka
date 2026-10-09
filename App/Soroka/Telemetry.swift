import AppKit
import Observation
import os
import SorokaDelivery
import SorokaInference
import SorokaMetrics
import SorokaTelemetry
import SwiftUI

private let telemetryLog = Logger(subsystem: "com.grshn.soroka", category: "telemetry")

/// Opt-in anonymous technical metrics: off until the user agrees (onboarding step «Технические метрики», or a one-time
/// prompt for people who finished onboarding before it existed), switchable in Settings → Конфиденциальность.
///
/// What may leave the Mac is fixed by `SorokaTelemetry` (privacy contract in `TelemetryPayload.swift` and plan.md):
/// latency percentiles, counts, compute placement and the Mac/OS/app class, never text, audio, keystrokes, app or
/// window names, exact timestamps, names, serial numbers or identifiers. Every 10 minutes, at background priority,
/// the new `PerfRecorder` values are merged into a local daily aggregate (only with consent); once a day it goes to
/// `SorokaModelsURL`/t/v1. Debug builds send only with `defaults write com.grshn.soroka.dev telemetryDev -bool YES`.
@MainActor @Observable final class Telemetry {
    static let shared = Telemetry()

    enum Consent: String {
        case undecided, granted, declined
    }

    /// UserDefaults: `Consent` raw value (absent: undecided, which sends nothing).
    static let consentKey = "telemetryConsent"
    /// UserDefaults: the choice was offered once (onboarding step shown or the launch prompt answered/closed).
    static let askedKey = "telemetryAsked"
    /// UserDefaults (Debug): allow sending from Soroka Dev.
    static let devKey = "telemetryDev"

    var consent: Consent {
        didSet {
            guard consent != oldValue else { return }
            UserDefaults.standard.set(consent.rawValue, forKey: Self.consentKey)
            if consent != .granted {
                store?.revokeConsent()
                lastSent = nil
            }
            _ = PerfRecorder.shared.drainPeriod() // the new period starts at the decision, not before it
        }
    }

    var asked: Bool {
        didSet { UserDefaults.standard.set(asked, forKey: Self.askedKey) }
    }

    /// When the last report went out (nil: none yet, or consent was withdrawn since).
    private(set) var lastSent: Date?
    /// Sending works in this build (Release with a configured host, Debug with `telemetryDev`).
    let isAvailable: Bool
    /// Why sending is off in this build (shown in Settings), nil when available.
    let unavailableReason: String?

    @ObservationIgnored let store: TelemetryStore?
    @ObservationIgnored private var started = false
    @ObservationIgnored private var promptWindow: NSWindow?

    #if DEBUG
    /// Result of the last «Отправить сейчас» (Debug only, not localized).
    private(set) var devStatus: String?
    #endif

    private init() {
        let defaults = UserDefaults.standard
        consent = defaults.string(forKey: Self.consentKey).flatMap(Consent.init(rawValue:)) ?? .undecided
        asked = defaults.bool(forKey: Self.askedKey)
        #if DEBUG
        let enabled = defaults.bool(forKey: Self.devKey) // Soroka Dev sends only when asked to
        #else
        let enabled = true
        #endif
        let info = Bundle.main.infoDictionary ?? [:]
        let base = (info["SorokaModelsURL"] as? String).flatMap(URL.init(string:)) ?? URL(string: "about:blank")!
        let transport = NestTelemetryTransport(baseURL: base, hmacKey: enabled ? NestCredentials.hmacKey : Data(),
                                               appVersion: info["CFBundleShortVersionString"] as? String ?? "0")
        // Both texts exist in every configuration, so Debug and Release extract the same String Catalog keys.
        let debugReason = String(localized: "Отладочная сборка не отправляет метрики.")
        let hostReason = String(localized: "В этой сборке не задан сервер метрик.")
        let reason: String? = !enabled ? debugReason : transport.isConfigured ? nil : hostReason
        unavailableReason = reason
        isAvailable = reason == nil
        store = reason == nil ? TelemetryStore(fileURL: Self.fileURL, transport: transport) : nil
        if consent != .granted { store?.revokeConsent() } // e.g. withdrawn while a send was failing
        lastSent = consent == .granted ? store?.lastSent : nil
    }

    /// `~/Library/Application Support/Soroka/telemetry.json` (Debug: `Soroka-Dev/`), a few KB of numbers.
    static var fileURL: URL {
        #if DEBUG
        DevTools.root.appending(path: "telemetry.json")
        #else
        URL.applicationSupportDirectory.appending(path: "Soroka/telemetry.json")
        #endif
    }

    // MARK: Choice

    func choose(_ granted: Bool) {
        consent = granted ? .granted : .declined
        asked = true
    }

    // MARK: Collection and sending

    /// At launch: the 10-minute background cycle and the model-placement listener. Never on the dictation path.
    func start() {
        guard let store, !started else { return }
        started = true
        Task.detached(priority: .background) {
            await Self.listenToModelLoads(store: store)
        }
        Task.detached(priority: .background) {
            try? await Task.sleep(for: .seconds(90)) // after launch work (engine load, prewarm)
            while !Task.isCancelled {
                await Self.shared.cycle(force: false)
                try? await Task.sleep(for: .seconds(600))
            }
        }
    }

    /// Merges new values into the local aggregate and sends it when due. The store work runs off the main actor.
    func cycle(force: Bool) async {
        guard let store else { return }
        let granted = consent == .granted
        let channel = channel
        let outcome = await Task.detached(priority: .background) { () -> TelemetryStore.Outcome in
            store.collect(PerfRecorder.shared.drainPeriod(), consented: granted)
            guard granted else { return .notConsented }
            return await store.sendIfDue(environment: Self.environment(channel: channel), consented: granted, force: force)
        }.value
        if outcome == .sent { lastSent = store.lastSent }
        if case .retryAt(let date) = outcome {
            telemetryLog.info("telemetry: retry after \(date.formatted(.iso8601), privacy: .public)")
        }
        #if DEBUG
        devStatus = "\(outcome)"
        #endif
    }

    /// Synchronous merge for `applicationWillTerminate` (the last minutes of a launch are not lost).
    func collectNow() {
        store?.collect(PerfRecorder.shared.drainPeriod(), consented: consent == .granted)
    }

    /// Debug «Отправить сейчас»: the pending period, ignoring the daily schedule.
    func sendNow() async {
        await cycle(force: true)
    }

    private nonisolated static func listenToModelLoads(store: TelemetryStore) async {
        var bridged: Set<UInt64> = []
        for await event in ModelLoadEvents.stream() {
            switch event.kind {
            case .cpuBridged:
                bridged.insert(event.load.id)
            case let .ready(source, milliseconds):
                let wasBridged = bridged.remove(event.load.id) != nil
                let consented = await MainActor.run { Self.shared.consent == .granted }
                store.recordLoad(asset: event.load.file, unit: event.load.unit, source: source.rawValue, bridged: wasBridged,
                                 milliseconds: milliseconds, consented: consented)
            case .failed:
                bridged.remove(event.load.id)
            case .queued, .started:
                break
            }
        }
    }

    /// "release", "beta" (the beta update channel or a beta version) or "dev" (Debug).
    var channel: String {
        #if DEBUG
        "dev"
        #else
        let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? ""
        return Updates.shared.beta || version.contains("beta") ? "beta" : "release"
        #endif
    }

    /// Mac class, versions and installed packs (no identifiers). Reads a small file: call it off the main actor.
    nonisolated static func environment(channel: String) -> TelemetryEnvironment {
        let info = Bundle.main.infoDictionary ?? [:]
        let packs = InstalledPacks.load(from: ModelLocator.modelsDirectory).packs.mapValues(\.version)
        return .current(appVersion: info["CFBundleShortVersionString"] as? String ?? "0",
                        appBuild: info["CFBundleVersion"] as? String ?? "0", channel: channel,
                        packs: packs, uiLanguage: Bundle.main.preferredLocalizations.first ?? "ru")
    }

    // MARK: «Что отправляется»

    /// The report the pending period would make now. Without consent nothing is collected, so this is an example
    /// built from this launch's measurements (Settings → Диагностика).
    func nextPayload() -> (payload: TelemetryPayload, isExample: Bool) {
        if consent == .granted, let store {
            collectNow()
            if let pending = store.pendingPayload(environment: Self.environment(channel: channel)) { return (pending, false) }
        }
        var example = TelemetryAggregate()
        example.merge(PerfRecorder.shared.histograms(), now: Date())
        return (example.payload(environment: Self.environment(channel: channel), now: Date()), true)
    }

    var lastPayload: TelemetryPayload? { consent == .granted ? store?.lastPayload : nil }

    // MARK: One-time prompt for existing installs

    /// People who finished onboarding before the metrics step get one small window on a later launch. It does not
    /// block anything; closing it counts as «Не отправлять» for now and it never comes back (Settings can change it).
    func offerIfNeeded(onboardingShown: Bool) {
        guard isAvailable, consent == .undecided, !asked, !onboardingShown,
              UserDefaults.standard.bool(forKey: SettingsKey.onboardingCompleted) else { return }
        Task {
            try? await Task.sleep(for: .seconds(20)) // after the menu-bar icon and the first engine load
            guard consent == .undecided, !asked else { return }
            showPrompt()
        }
    }

    func showPrompt() {
        asked = true
        let window = NSWindow(contentRect: .zero, styleMask: [.titled, .closable], backing: .buffered, defer: false)
        window.title = String(localized: "Технические метрики", comment: "Window title of the one-time consent prompt")
        window.isReleasedWhenClosed = false
        window.contentViewController = NSHostingController(rootView: TelemetryPromptView { [weak window] in window?.close() })
        window.center()
        promptWindow = window
        NSApp.activate()
        window.makeKeyAndOrderFront(nil)
    }
}

// MARK: - Views

/// Never sent, in one sentence (onboarding, the prompt, Settings, «Что отправляется»).
enum TelemetryCopy {
    static let explanation = String(localized: "Если вы разрешите, раз в день Soroka будет отправлять обезличенные замеры: задержки распознавания и вставки, на чём работают модели, модель Mac, версии macOS и Soroka.")
    static let neverSent = String(localized: "Никогда не отправляются текст, звук, нажатия клавиш, названия приложений, окон и документов, точное время событий, имена, серийный номер и постоянные идентификаторы.")
}

/// «Отправлять» / «Не отправлять» side by side, equal weight, nothing pre-selected until the user picks.
struct TelemetryChoiceButtons: View {
    @Bindable private var telemetry = Telemetry.shared
    var onChoice: () -> Void = {}

    var body: some View {
        HStack(spacing: 12) {
            choice(true, "Отправлять")
            choice(false, "Не отправлять")
        }
    }

    private func choice(_ granted: Bool, _ title: LocalizedStringKey) -> some View {
        let selected = telemetry.consent == (granted ? .granted : .declined)
        return Button {
            telemetry.choose(granted)
            onChoice()
        } label: {
            Label(title, systemImage: selected ? "checkmark.circle.fill" : "circle")
                .frame(maxWidth: .infinity)
        }
        .controlSize(.large)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

/// The one-time window for existing installs.
struct TelemetryPromptView: View {
    let close: () -> Void
    @State private var showsPayload = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label {
                Text("Помочь сделать Soroka быстрее?").font(.title3.weight(.semibold))
            } icon: {
                Image(systemName: "chart.bar.xaxis").foregroundStyle(.tint)
            }
            Text(TelemetryCopy.explanation)
                .fixedSize(horizontal: false, vertical: true)
            Text(TelemetryCopy.neverSent)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Button("Что отправляется…") { showsPayload = true }
                .buttonStyle(.link)
            TelemetryChoiceButtons(onChoice: close)
            Text("Изменить решение можно в Настройках, в разделе «Конфиденциальность».")
                .font(.callout)
                .foregroundStyle(.secondary)
        }
        .padding(20)
        .frame(width: 440)
        .sheet(isPresented: $showsPayload) { TelemetryPayloadView() }
    }
}

/// Developer settings → О программе (the simple Settings page has its own switch).
struct TelemetrySection: View {
    @Bindable private var telemetry = Telemetry.shared
    @State private var showsPayload = false

    var body: some View {
        Section {
            Toggle("Отправлять технические метрики", isOn: Binding(
                get: { telemetry.consent == .granted },
                set: { telemetry.choose($0) }))
                .disabled(!telemetry.isAvailable && telemetry.consent != .granted)
            if telemetry.consent == .granted {
                LabeledContent("Последняя отправка") {
                    if let date = telemetry.lastSent {
                        Text(date, format: .dateTime.day().month().hour().minute())
                    } else {
                        Text("Ещё не было")
                    }
                }
            }
            Button("Что отправляется…") { showsPayload = true }
            #if DEBUG
            if telemetry.isAvailable {
                HStack {
                    Button(String("Отправить сейчас")) { Task { await telemetry.sendNow() } }
                    if let status = telemetry.devStatus { Text(verbatim: status).foregroundStyle(.secondary) }
                }
            }
            #endif
        } header: {
            Text("Технические метрики")
        } footer: {
            VStack(alignment: .leading, spacing: 4) {
                Text(TelemetryCopy.explanation)
                Text(TelemetryCopy.neverSent)
                if let reason = telemetry.unavailableReason { Text(reason) }
            }
        }
        .sheet(isPresented: $showsPayload) { TelemetryPayloadView() }
    }
}

/// The exact JSON of the next report (or of this launch, as an example, without consent) and of the last one sent.
struct TelemetryPayloadView: View {
    enum Which: Hashable { case next, last }

    @Environment(\.dismiss) private var dismiss
    @State private var which = Which.next
    @State private var next: (payload: TelemetryPayload, isExample: Bool)?
    private let telemetry = Telemetry.shared

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Что отправляется").font(.title2.weight(.semibold))
            Picker(selection: $which) {
                Text("Следующая отправка").tag(Which.next)
                Text("Последняя отправка").tag(Which.last)
            } label: {
                EmptyView()
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .disabled(telemetry.lastPayload == nil)
            Text(caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            ScrollView([.vertical, .horizontal]) {
                Text(verbatim: json)
                    .font(.body.monospaced())
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
            }
            .background(.background.secondary, in: .rect(cornerRadius: 8))
            Text(TelemetryCopy.neverSent)
                .font(.callout)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            HStack {
                Spacer()
                Button("Готово") { dismiss() }.keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 560, height: 560)
        .onAppear { next = telemetry.nextPayload() }
    }

    private var json: String {
        switch which {
        case .next: next?.payload.prettyJSON() ?? ""
        case .last: telemetry.lastPayload?.prettyJSON() ?? ""
        }
    }

    private var caption: String {
        switch which {
        case .last:
            String(localized: "Последний отчёт в том виде, в каком он ушёл.")
        case .next where next?.isExample ?? true:
            String(localized: "Пример по замерам этого запуска. Пока вы не разрешили отправку, Soroka ничего не собирает и не отправляет.")
        case .next:
            String(localized: "Отчёт, который уйдёт при следующей отправке, если ничего больше не добавится.")
        }
    }
}
