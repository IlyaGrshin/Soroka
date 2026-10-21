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
        var fade: Task<Void, Never>?
        var generation = 0
    }

    private let state = Mutex(State())
    /// `duck` and `restore` run here in call order (HAL queries stay off the caller's thread, the key press path).
    private let queue = DispatchQueue(label: "com.grshn.soroka.duck", qos: .userInitiated)
    private static let pendingKey = "outputDuckerPending"
    private static let step: Duration = .milliseconds(16)

    public init(level: Float = 0.25, fadeDown: Duration = .milliseconds(200), fadeUp: Duration = .milliseconds(350)) {
        self.level = level
        self.fadeDown = fadeDown
        self.fadeUp = fadeUp
        Self.restorePending()
    }

    /// Fades the output down if something else is playing and nothing is recording. No-op if already ducked.
    public func duck() { queue.async { self.duckNow() } }

    /// Fades back to the original volume, unless the user changed it meanwhile.
    public func restore() { queue.async { self.restoreNow() } }

    private func duckNow() {
        guard state.withLock({ $0.device == nil }), let device = MicHAL.defaultOutputDevice(),
              let volume = Self.volume(device), volume > 0, Self.isSettable(device), Self.othersPlayingNoCall() else { return }
        let target = volume * level
        UserDefaults.standard.set([Self.uid(device) ?? "", volume] as [Any], forKey: Self.pendingKey)
        state.withLock { s in
            s.device = device
            s.original = volume
            s.applied = volume
        }
        fade(device, from: volume, to: target, over: fadeDown)
    }

    private func restoreNow() {
        let ducked = state.withLock { s -> (AudioDeviceID, Float, Float)? in
            guard let device = s.device else { return nil }
            s.device = nil
            s.fade?.cancel()
            s.generation += 1
            return (device, s.original, s.applied)
        }
        guard let (device, original, applied) = ducked else { return }
        UserDefaults.standard.removeObject(forKey: Self.pendingKey)
        // Generous: devices round the volume to their own steps.
        guard let current = Self.volume(device), abs(current - applied) < 0.05 else { return }
        fade(device, from: current, to: original, over: fadeUp)
    }

    private func fade(_ device: AudioDeviceID, from: Float, to: Float, over duration: Duration) {
        let steps = max(1, Int((duration / Self.step).rounded()))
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

    static func uid(_ device: AudioDeviceID) -> String? { HAL.string(device, kAudioDevicePropertyDeviceUID) }

    /// Another process is playing, and none is recording (a call: its volume stays as it is).
    static func othersPlayingNoCall() -> Bool {
        let me = getpid()
        var playing = false
        for object in CallDetector.processObjects() where CallDetector.pid(object) != me {
            if CallDetector.isRunningInput(object) { return false }
            if CallDetector.isRunningOutput(object) { playing = true }
        }
        return playing
    }

    /// The previous run quit while ducked: put the volume back if the same device is still the output.
    private static func restorePending() {
        guard let pending = UserDefaults.standard.array(forKey: pendingKey), pending.count == 2,
              let uid = pending[0] as? String, let volume = (pending[1] as? NSNumber)?.floatValue else { return }
        UserDefaults.standard.removeObject(forKey: pendingKey)
        guard let device = MicHAL.defaultOutputDevice(), Self.uid(device) == uid else { return }
        duckLog.info("restoring the output volume left ducked by the previous run")
        setVolume(device, volume)
    }
}

private let duckLog = Logger(subsystem: "com.grshn.soroka", category: "duck")
