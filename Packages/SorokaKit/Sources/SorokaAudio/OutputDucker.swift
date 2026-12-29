import AudioToolbox
import CoreAudio
import Foundation
import OSLog
import Synchronization

/// Turns the default output down while the user dictates (music, a video playing) and back up afterwards, with short
/// fades. Only when another process is playing and none is recording (a call keeps its volume). The volume is the
/// device's main volume, the one the menu bar slider moves; a device without a settable volume is left alone.
///
/// If the user moves the volume while it is down, it stays where they put it. The original volume is kept in user
/// defaults while ducked, so a crash or quit mid-dictation restores it at the next launch (`init`).
///
/// A Bluetooth headset that is also the microphone is muted instead, once it is in its call profile: that profile has
/// a volume of its own (AirPods Pro: 0.0625 against 0.0078 for music), and its lowest step was still louder than the
/// music before the switch (0.0625 → 0.0156 is −2.4 dB, bluetoothd «Volume did update to 0»; 2026-11-03).
public final class OutputDucker: Sendable {
    /// The ducked volume as a fraction of the original.
    public let level: Float
    public let fadeDown: Duration
    public let fadeUp: Duration

    private struct State {
        var device: AudioDeviceID?
        var original: Float = 0
        /// The volume we set last (a different reading means the user moved it).
        var applied: Float = 0
        /// The headset muted instead (`muteNow`).
        var muted = false
        var fade: Task<Void, Never>?
        var generation = 0
        /// Waiting for the headset's call profile (`duck(microphone:)`).
        var profileWait: HALPropertyListener?
        var waits = 0
    }

    private let state = Mutex(State())
    /// `duck` and `restore` run here in call order (HAL queries stay off the caller's thread, the key press path).
    private let queue = DispatchQueue(label: "com.grshn.soroka.duck", qos: .userInitiated)
    private static let pendingKey = "outputDuckerPending"
    private static let mutedKey = "outputDuckerMuted"
    private static let step: Duration = .milliseconds(16)
    /// Below this a Bluetooth headset is in its call profile (16 or 24 kHz; music: 44.1 or 48 kHz).
    private static let callProfileRate = 44_100.0
    private static let profileTimeout: DispatchTimeInterval = .seconds(4)

    public init(level: Float = 0.25, fadeDown: Duration = .milliseconds(200), fadeUp: Duration = .milliseconds(350)) {
        self.level = level
        self.fadeDown = fadeDown
        self.fadeUp = fadeUp
        Self.restorePending()
    }

    /// Fades the output down if something else is playing and nothing is recording. No-op if already ducked.
    /// `microphone`: the device the dictation records from (a headset that is also the output waits for its profile).
    public func duck(microphone: AudioDeviceID? = nil) { queue.async { self.duckNow(microphone: microphone) } }

    /// Fades back to the original volume, unless the user changed it meanwhile.
    public func restore() { queue.async { self.restoreNow() } }

    private func duckNow(microphone: AudioDeviceID?) {
        guard state.withLock({ $0.device == nil && $0.profileWait == nil }), let device = MicHAL.defaultOutputDevice()
        else { return }
        if let microphone, MicHAL.isBluetooth(device), Self.sameHeadset(device, microphone) {
            waitForCallProfile(device)
            return
        }
        guard let volume = Self.volume(device), volume > 0, Self.isSettable(device), Self.othersPlayingNoCall() else { return }
        let target = volume * level
        UserDefaults.standard.set([Self.uid(device) ?? "", volume] as [Any], forKey: Self.pendingKey)
        state.withLock { s in
            s.device = device
            s.original = volume
            s.applied = volume
        }
        fade(device, from: volume, to: target, over: fadeDown)
    }

    /// Ducks `device` once its rate is the call profile's (now, or when it changes); gives up after `profileTimeout`
    /// or on `restore`.
    private func waitForCallProfile(_ device: AudioDeviceID) {
        let wait = state.withLock { s -> Int in
            s.waits += 1
            return s.waits
        }
        let current: @Sendable () -> Bool = { [weak self] in self?.state.withLock { $0.waits == wait } ?? false }
        let check: @Sendable () -> Void = { [weak self] in
            guard let self, current(), let rate = MicHAL.nominalSampleRate(device), rate < Self.callProfileRate else { return }
            self.state.withLock { $0.profileWait?.cancel(); $0.profileWait = nil }
            self.muteOnceSettable(device, tries: 10, while: current)
        }
        state.withLock { $0.profileWait = HALPropertyListener(object: device, selector: kAudioDevicePropertyNominalSampleRate,
                                                              queue: queue, handler: check) }
        // AirPods switch in ≈ 0.15 s: often before the listener is in place (2026-11-03).
        queue.async(execute: check)
        queue.asyncAfter(deadline: .now() + Self.profileTimeout) { [weak self] in
            guard let self, current() else { return }
            self.state.withLock { $0.profileWait?.cancel(); $0.profileWait = nil }
        }
    }

    /// The controls answer again a moment after the rate changes (not settable for ≈ 0.1 s).
    private func muteOnceSettable(_ device: AudioDeviceID, tries: Int, while current: @escaping @Sendable () -> Bool) {
        queue.asyncAfter(deadline: .now() + .milliseconds(100)) { [weak self] in
            guard let self, current() else { return }
            if Self.isMuteSettable(device) {
                self.muteNow(device)
            } else if tries > 1 {
                self.muteOnceSettable(device, tries: tries - 1, while: current)
            }
        }
    }

    private func muteNow(_ device: AudioDeviceID) {
        guard state.withLock({ $0.device == nil }), Self.isMuted(device) == false, Self.othersPlayingNoCall() else { return }
        UserDefaults.standard.set(Self.uid(device) ?? "", forKey: Self.mutedKey)
        state.withLock { s in
            s.device = device
            s.muted = true
        }
        Self.setMuted(device, true)
    }

    private func restoreNow() {
        state.withLock { s in
            s.profileWait?.cancel()
            s.profileWait = nil
            s.waits += 1
        }
        let ducked = state.withLock { s -> (AudioDeviceID, Float, Float, Bool)? in
            guard let device = s.device else { return nil }
            defer { s.muted = false }
            s.device = nil
            s.fade?.cancel()
            s.generation += 1
            return (device, s.original, s.applied, s.muted)
        }
        guard let (device, original, applied, muted) = ducked else { return }
        if muted {
            UserDefaults.standard.removeObject(forKey: Self.mutedKey)
            // Unmuted by the user meanwhile: left alone.
            if Self.isMuted(device) == true { Self.setMuted(device, false) }
            return
        }
        UserDefaults.standard.removeObject(forKey: Self.pendingKey)
        // Generous: devices round the volume to their own steps.
        guard let current = Self.volume(device), abs(current - applied) < 0.05 else { return }
        fade(device, from: current, to: original, over: fadeUp)
    }

    private func fade(_ device: AudioDeviceID, from: Float, to: Float, over duration: Duration) {
        // Bluetooth headphones in one step: every volume set reaches them as a manual change (AirPods feed each into
        // Personalized Volume; a fade was ~20 of them, 2026-11-03).
        let steps = MicHAL.isBluetooth(device) ? 1 : max(1, Int((duration / Self.step).rounded()))
        let generation = state.withLock { s -> Int in
            s.fade?.cancel()
            s.generation += 1
            return s.generation
        }
        let task = Task.detached(priority: .userInitiated) { [weak self] in
            for i in 1...steps {
                guard !Task.isCancelled, let self else { return }
                let t = Float(i) / Float(steps)
                let eased = 1 - (1 - t) * (1 - t) // ease-out
                let value = from + (to - from) * eased
                let stillOurs = self.state.withLock { s -> Bool in
                    guard s.generation == generation else { return false }
                    s.applied = value
                    return true
                }
                guard stillOurs else { return }
                Self.setVolume(device, value)
                if i < steps { try? await Task.sleep(for: Self.step) }
            }
        }
        state.withLock { s in if s.generation == generation { s.fade = task } }
    }

    // MARK: HAL

    private static var volumeAddress: AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: kAudioHardwareServiceDeviceProperty_VirtualMainVolume,
                                   mScope: kAudioDevicePropertyScopeOutput, mElement: kAudioObjectPropertyElementMain)
    }

    static func volume(_ device: AudioDeviceID) -> Float? {
        var address = volumeAddress
        guard AudioObjectHasProperty(device, &address) else { return nil }
        var value = Float32(0)
        var size = UInt32(MemoryLayout<Float32>.size)
        guard AudioObjectGetPropertyData(device, &address, 0, nil, &size, &value) == noErr else { return nil }
        return value
    }

    static func isSettable(_ device: AudioDeviceID) -> Bool {
        var address = volumeAddress
        var settable: DarwinBoolean = false
        return AudioObjectIsPropertySettable(device, &address, &settable) == noErr && settable.boolValue
    }

    static func setVolume(_ device: AudioDeviceID, _ value: Float) {
        var address = volumeAddress
        var volume = Float32(min(max(value, 0), 1))
        AudioObjectSetPropertyData(device, &address, 0, nil, UInt32(MemoryLayout<Float32>.size), &volume)
    }

    private static var muteAddress: AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyMute, mScope: kAudioDevicePropertyScopeOutput,
                                   mElement: kAudioObjectPropertyElementMain)
    }

    static func isMuted(_ device: AudioDeviceID) -> Bool? {
        var address = muteAddress
        guard AudioObjectHasProperty(device, &address) else { return nil }
        var value = UInt32(0)
        var size = UInt32(MemoryLayout<UInt32>.size)
        guard AudioObjectGetPropertyData(device, &address, 0, nil, &size, &value) == noErr else { return nil }
        return value != 0
    }

    static func isMuteSettable(_ device: AudioDeviceID) -> Bool {
        var address = muteAddress
        var settable: DarwinBoolean = false
        return AudioObjectIsPropertySettable(device, &address, &settable) == noErr && settable.boolValue
    }

    static func setMuted(_ device: AudioDeviceID, _ muted: Bool) {
        var address = muteAddress
        var value = UInt32(muted ? 1 : 0)
        AudioObjectSetPropertyData(device, &address, 0, nil, UInt32(MemoryLayout<UInt32>.size), &value)
    }

    static func uid(_ device: AudioDeviceID) -> String? { HAL.string(device, kAudioDevicePropertyDeviceUID) }

    /// One Bluetooth headset is two devices, `<address>:output` and `<address>:input` (AirPods Pro, 2026-11-03; not
    /// each other's related devices).
    static func sameHeadset(_ output: AudioDeviceID, _ input: AudioDeviceID) -> Bool {
        guard output != input else { return true }
        let address = { (device: AudioDeviceID) in uid(device)?.split(separator: ":").first.map(String.init) }
        guard let a = address(output), let b = address(input) else { return false }
        return a == b
    }

    /// Another process is playing, and none is recording (a call: its volume stays as it is).
    static func othersPlayingNoCall() -> Bool {
        let me = getpid()
        var playing = false
        for object in AudioProcesses.objects() where AudioProcesses.pid(object) != me {
            if AudioProcesses.isRunningInput(object) { return false }
            if AudioProcesses.isRunningOutput(object) { playing = true }
        }
        return playing
    }

    /// The previous run quit while ducked: put the volume back (unmute) if the same device is still the output.
    private static func restorePending() {
        if let uid = UserDefaults.standard.string(forKey: mutedKey) {
            UserDefaults.standard.removeObject(forKey: mutedKey)
            if let device = MicHAL.defaultOutputDevice(), Self.uid(device) == uid {
                duckLog.info("unmuting the output left muted by the previous run")
                setMuted(device, false)
            }
        }
        guard let pending = UserDefaults.standard.array(forKey: pendingKey), pending.count == 2,
              let uid = pending[0] as? String, let volume = (pending[1] as? NSNumber)?.floatValue else { return }
        UserDefaults.standard.removeObject(forKey: pendingKey)
        guard let device = MicHAL.defaultOutputDevice(), Self.uid(device) == uid else { return }
        duckLog.info("restoring the output volume left ducked by the previous run")
        setVolume(device, volume)
    }
}

private let duckLog = Logger(subsystem: "com.grshn.soroka", category: "duck")
