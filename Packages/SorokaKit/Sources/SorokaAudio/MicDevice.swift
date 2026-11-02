import AudioToolbox
import CoreAudio
import Foundation
import IOKit

/// The input device a microphone graph was built for: the default input and its nominal sample rate. A graph whose
/// signature no longer matches the system's is stale (AirPods connected, a USB mic plugged in, the default input
/// changed in System Settings, the device switched rate).
public struct MicDeviceSignature: Equatable, Sendable {
    public var device: AudioDeviceID
    public var sampleRate: Double
    /// A Bluetooth headset: its first buffer comes only after it switches to the headset profile (seconds).
    public var bluetooth: Bool

    public init(device: AudioDeviceID, sampleRate: Double, bluetooth: Bool = false) {
        self.device = device
        self.sampleRate = sampleRate
        self.bluetooth = bluetooth
    }
}

/// What a device change means for the microphone graph (pure, unit-tested; `MicSource` executes it under its lock).
public enum MicDevicePlan {
    public enum Action: Equatable, Sendable {
        /// The graph still matches the device.
        case none
        /// Rebuild before the next capture (idle; cheap, but not worth doing now).
        case markStale
        /// Idle: tear the graph down and build it for the current device now (the next capture starts at full speed).
        case rebuild
        /// Mid-capture: rebuild on the current device and keep feeding the same stream.
        case rebuildAndResume
        /// Mid-capture with no input device left: deliver what was captured and finish the stream.
        case endCapture
    }

    /// - Parameters:
    ///   - built: the graph's device (nil: no graph, the next capture builds one anyway).
    ///   - current: the system's default input now (nil: no input device).
    ///   - inputRunning: whether the graph's IO is running (a configuration change stops AVAudioEngine).
    ///   - alwaysOn: `keepWarm == nil`, the input should be running even between captures.
    ///   - reconfigured: the graph's own unit reported a configuration change (not just the default device).
    ///   - formatChanged: the device's stream now runs at another rate than the graph was connected with (a Bluetooth
    ///     headset entering its call profile): the engine may keep "running" without ever delivering a buffer.
    public static func action(built: MicDeviceSignature?, current: MicDeviceSignature?, capturing: Bool,
                              inputRunning: Bool, alwaysOn: Bool, reconfigured: Bool, formatChanged: Bool = false) -> Action {
        guard let built else { return .none }
        if capturing {
            guard current != nil else { return .endCapture }
            return current != built || !inputRunning || formatChanged ? .rebuildAndResume : .none
        }
        guard current != nil else { return .markStale }
        if current != built { return .rebuild }
        if alwaysOn && (!inputRunning || formatChanged) { return .rebuild }
        return reconfigured || formatChanged ? .markStale : .none
    }
}

/// A microphone for the user's own order (Settings → Диктовка → «Свой порядок»), as the HAL lists it now.
public struct MicInputInfo: Sendable, Equatable, Identifiable {
    public var id: String { uid }
    public let device: AudioDeviceID
    /// Stable across reconnects and restarts (`kAudioDevicePropertyDeviceUID`).
    public let uid: String
    public let name: String
    public let builtIn: Bool

    public init(device: AudioDeviceID, uid: String, name: String, builtIn: Bool) {
        self.device = device
        self.uid = uid
        self.name = name
        self.builtIn = builtIn
    }
}

/// Why an input delivers only zeros (`MicSource.onDigitalSilence`): what the user can fix.
public enum MicSilenceCause: Sendable, Equatable {
    /// The device's input is muted (a mute switch, Audio MIDI Setup, another app).
    case muted
    /// Its input volume is at zero (System Settings → Sound → Input).
    case volumeZero
    /// The Mac's own microphone with the lid closed: disconnected in hardware.
    case lidClosed
    /// None of the above: no microphone permission, a virtual device sending nothing, a broken device.
    case unknown
}

/// HAL queries for the default input device.
public enum MicHAL {
    public static func defaultInputDevice() -> AudioDeviceID? {
        var device = AudioDeviceID(0)
        guard HAL.get(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultInputDevice, &device),
              device != kAudioObjectUnknown else { return nil }
        return device
    }

    public static func nominalSampleRate(_ device: AudioDeviceID) -> Double? {
        var rate = Float64(0)
        guard HAL.get(device, kAudioDevicePropertyNominalSampleRate, &rate), rate > 0 else { return nil }
        return rate
    }

    /// The rate `device`'s first input stream delivers now (its virtual format), which the engine has to be connected
    /// with. The nominal rate is not always it: AirPods Pro (2026-11-02) once reported 24 kHz nominal while the stream
    /// the engine was connected to went 48 → 24 kHz, and that engine never delivered a buffer.
    static func inputStreamRate(_ device: AudioDeviceID) -> Double? {
        var address = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams, mScope: kAudioDevicePropertyScopeInput,
                                                 mElement: kAudioObjectPropertyElementMain)
        var size = UInt32(MemoryLayout<AudioStreamID>.size)
        var stream = AudioStreamID(0)
        guard AudioObjectGetPropertyData(device, &address, 0, nil, &size, &stream) == noErr, stream != 0 else { return nil }
        var format = AudioStreamBasicDescription()
        guard HAL.get(stream, kAudioStreamPropertyVirtualFormat, &format), format.mSampleRate > 0 else { return nil }
        return format.mSampleRate
    }

    /// What kind of microphone `device` is, for the telemetry of inputs that give no audio (`mic.no_input_<kind>`).
    static func kind(_ device: AudioDeviceID) -> String {
        guard let transport = transportType(device) else { return "other" }
        switch transport {
        case kAudioDeviceTransportTypeBuiltIn: return "builtin"
        case kAudioDeviceTransportTypeBluetooth, kAudioDeviceTransportTypeBluetoothLE: return "bluetooth"
        case kAudioDeviceTransportTypeVirtual, kAudioDeviceTransportTypeAggregate, kAudioDeviceTransportTypeAutoAggregate:
            return "virtual"
        default: return rankable(transport) ? "wired" : "other"
        }
    }

    /// The input to record from and its rate now (nil: no input device): the default input, or with `preferBuiltIn`
    /// the Mac's own microphone while the default is a Bluetooth headset (unless the lid is closed). A headset's
    /// microphone switches it from its music profile to the headset one: playback stutters and turns to phone
    /// quality, and the first buffer takes up to seconds (AirPods Pro: 0.7–3.4 s, 2026-10-21, plan.md).
    /// With the lid closed the Mac's own microphone hears nothing: a connected wired input is taken instead.
    /// `ranking` (the user's order, UIDs top first): its first connected microphone wins; none → as above.
    public static func currentSignature(preferBuiltIn: Bool = false, ranking: [String]? = nil) -> MicDeviceSignature? {
        let closed = lidClosed()
        if let ranking, let ranked = rankedInput(ranking, among: selectableInputs(), lidClosed: closed) {
            return signature(ranked)
        }
        guard var device = defaultInputDevice() else { return nil }
        if preferBuiltIn, isBluetooth(device), !closed, let builtIn = builtInInputDevice() { device = builtIn }
        if closed, transportType(device) == kAudioDeviceTransportTypeBuiltIn,
           let external = externalInput(among: inputDevices().map { ($0, transportType($0)) }) { device = external }
        return signature(device)
    }

    private static func signature(_ device: AudioDeviceID) -> MicDeviceSignature? {
        guard let rate = nominalSampleRate(device) else { return nil }
        return MicDeviceSignature(device: device, sampleRate: rate, bluetooth: isBluetooth(device))
    }

    /// The first connected microphone of `ranking` (UIDs, top first); the Mac's own is skipped with the lid closed.
    static func rankedInput(_ ranking: [String], among inputs: [MicInputInfo], lidClosed: Bool) -> AudioDeviceID? {
        ranking.lazy.compactMap { uid in inputs.first { $0.uid == uid && !($0.builtIn && lidClosed) } }.first?.device
    }

    /// The connected microphones the user can choose (Settings → «Микрофон»), with their UIDs and names: those that
    /// hear the room right away (`rankable`) and Bluetooth headsets (a deliberate choice; never taken on their own).
    public static func selectableInputs() -> [MicInputInfo] {
        inputDevices().compactMap { device in
            let transport = transportType(device)
            guard rankable(transport) || isBluetooth(device), let uid = HAL.string(device, kAudioDevicePropertyDeviceUID) else { return nil }
            return MicInputInfo(device: device, uid: uid, name: HAL.string(device, kAudioObjectPropertyName) ?? uid,
                                builtIn: transport == kAudioDeviceTransportTypeBuiltIn)
        }
    }

    /// Microphones that hear the room right away: the Mac's own and wired ones (USB, Thunderbolt, a display's). Not
    /// Bluetooth (AirPods: the first sound 0.7–3.4 s after the key, the music turns to phone quality, plan.md
    /// «AirPods…»), a virtual device or an aggregate (BlackHole, Krisp, Zoom: no live sound of their own), an iPhone
    /// over Continuity (listed whenever the phone is near, maybe in a pocket), nor an unknown transport.
    static func rankable(_ transport: UInt32?) -> Bool {
        guard let transport else { return false }
        return ![kAudioDeviceTransportTypeBluetooth, kAudioDeviceTransportTypeBluetoothLE, kAudioDeviceTransportTypeVirtual,
                 kAudioDeviceTransportTypeAggregate, kAudioDeviceTransportTypeAutoAggregate,
                 kAudioDeviceTransportTypeContinuityCaptureWired, kAudioDeviceTransportTypeContinuityCaptureWireless,
                 kAudioDeviceTransportTypeUnknown].contains(transport)
    }

    /// Calls `handler` (on a private queue) when a device is connected or disconnected; returns the cancel.
    public static func watchDevices(_ handler: @escaping @Sendable () -> Void) -> (@Sendable () -> Void)? {
        guard let listener = HALPropertyListener(object: AudioObjectID(kAudioObjectSystemObject), selector: kAudioHardwarePropertyDevices,
                                                 queue: DispatchQueue(label: "com.grshn.soroka.mic.devices"), handler: handler)
        else { return nil }
        return { listener.cancel() }
    }

    static func transportType(_ device: AudioDeviceID) -> UInt32? {
        var transport = UInt32(0)
        return HAL.get(device, kAudioDevicePropertyTransportType, &transport) ? transport : nil
    }

    static func isBluetooth(_ device: AudioDeviceID) -> Bool {
        let transport = transportType(device)
        return transport == kAudioDeviceTransportTypeBluetooth || transport == kAudioDeviceTransportTypeBluetoothLE
    }

    /// The Mac's own microphone (built-in transport with input streams), if it has one.
    static func builtInInputDevice() -> AudioDeviceID? {
        inputDevices().first { transportType($0) == kAudioDeviceTransportTypeBuiltIn }
    }

    /// Devices with input streams, in the HAL's order.
    static func inputDevices() -> [AudioDeviceID] {
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        let system = AudioObjectID(kAudioObjectSystemObject)
        guard AudioObjectGetPropertyDataSize(system, &address, 0, nil, &size) == noErr else { return [] }
        var devices = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(system, &address, 0, nil, &size, &devices) == noErr else { return [] }
        return devices.filter(hasInput)
    }

    /// The input to take while the lid is closed (pure: input devices and their transports): the first wired one
    /// (`rankable`, not the Mac's own). Not Bluetooth either: in practice it gives no sound for a short phrase.
    static func externalInput(among devices: [(device: AudioDeviceID, transport: UInt32?)]) -> AudioDeviceID? {
        devices.first { rankable($0.transport) && $0.transport != kAudioDeviceTransportTypeBuiltIn }?.device
    }

    static func hasInput(_ device: AudioDeviceID) -> Bool {
        var address = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams, mScope: kAudioDevicePropertyScopeInput,
                                                 mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        return AudioObjectGetPropertyDataSize(device, &address, 0, nil, &size) == noErr && size > 0
    }

    /// A MacBook's lid is closed: its built-in microphone is disconnected in hardware and records silence.
    public static func lidClosed() -> Bool {
        let root = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOPMrootDomain"))
        guard root != 0 else { return false }
        defer { IOObjectRelease(root) }
        let value = IORegistryEntryCreateCFProperty(root, "AppleClamshellState" as CFString, kCFAllocatorDefault, 0)
        return (value?.takeRetainedValue() as? Bool) ?? false
    }

    /// Why `device` records only zeros, as far as the HAL tells.
    public static func silenceCause(_ device: AudioDeviceID) -> MicSilenceCause {
        if transportType(device) == kAudioDeviceTransportTypeBuiltIn, lidClosed() { return .lidClosed }
        if inputMuted(device) { return .muted }
        if let volume = inputVolume(device), volume < 0.001 { return .volumeZero }
        return .unknown
    }

    /// Devices put the input's mute and volume on the main element or on the channels.
    private static let inputElements: [AudioObjectPropertyElement] = [kAudioObjectPropertyElementMain, 1, 2]

    static func inputMuted(_ device: AudioDeviceID) -> Bool {
        inputElements.contains { element in
            var muted = UInt32(0)
            return inputProperty(device, kAudioDevicePropertyMute, element, &muted) && muted != 0
        }
    }

    /// The input volume (0–1; the loudest element), nil if the device has none.
    static func inputVolume(_ device: AudioDeviceID) -> Float32? {
        inputElements.compactMap { element -> Float32? in
            var volume = Float32(0)
            return inputProperty(device, kAudioDevicePropertyVolumeScalar, element, &volume) ? volume : nil
        }.max()
    }

    private static func inputProperty<T: BitwiseCopyable>(_ device: AudioDeviceID, _ selector: AudioObjectPropertySelector,
                                                          _ element: AudioObjectPropertyElement, _ value: inout T) -> Bool {
        var address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioDevicePropertyScopeInput, mElement: element)
        guard AudioObjectHasProperty(device, &address) else { return false }
        var size = UInt32(MemoryLayout<T>.size)
        return AudioObjectGetPropertyData(device, &address, 0, nil, &size, &value) == noErr
    }

    /// IO running on `device` in any process (the menu-bar microphone indicator follows the input's).
    public static func isRunningSomewhere(_ device: AudioDeviceID) -> Bool {
        var running = UInt32(0)
        return HAL.get(device, kAudioDevicePropertyDeviceIsRunningSomewhere, &running) && running != 0
    }

    public static func defaultOutputDevice() -> AudioDeviceID? {
        var device = AudioDeviceID(0)
        guard HAL.get(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultOutputDevice, &device),
              device != kAudioObjectUnknown else { return nil }
        return device
    }
}
