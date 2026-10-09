import Darwin
import Foundation
import IOKit.ps

/// Process resource snapshot: CPU time per thread (grouped by thread name), memory, thermal state, power source.
/// One sample walks the task's threads (`task_threads` + `THREAD_EXTENDED_INFO`): ~50–150 µs for ~60 threads.
/// Two samples give CPU% (`ProcessSampler.delta`). Used by the developer resource panel; never on a hot path.
public struct ProcessSample: Sendable {
    public var time: Date
    /// mach_continuous_time ticks of the sample.
    public var ticks: UInt64
    /// CPU seconds (user + system) per thread group since thread start (live threads only).
    public var cpuByGroup: [String: Double]
    /// CPU seconds of the whole task: terminated threads (`task_info`) + live threads.
    public var cpuTotal: Double
    public var threadCount: Int
    public var residentBytes: UInt64
    public var footprintBytes: UInt64
    public var thermalState: ProcessInfo.ThermalState
    public var powerSource: String
    public var lowPowerMode: Bool
}

/// CPU% between two samples (100% = one core).
public struct ProcessLoad: Sendable, Identifiable {
    public var id: UInt64 { ticks }
    public var ticks: UInt64
    public var time: Date
    public var cpuPercent: Double
    public var cpuPercentByGroup: [String: Double]
    public var residentBytes: UInt64
    public var footprintBytes: UInt64
    public var threadCount: Int
    public var thermalState: ProcessInfo.ThermalState
    public var powerSource: String
    public var lowPowerMode: Bool
}

public enum ProcessSampler {
    public static func sample() -> ProcessSample {
        var groups: [String: Double] = [:]
        var live = 0.0
        var threads: thread_act_array_t?
        var count: mach_msg_type_number_t = 0
        let task = mach_task_self_
        if task_threads(task, &threads, &count) == KERN_SUCCESS, let threads {
            for i in 0..<Int(count) {
                let thread = threads[i]  // task_threads lists the main thread first
                var info = thread_extended_info_data_t()
                var infoCount = mach_msg_type_number_t(MemoryLayout<thread_extended_info_data_t>.size / MemoryLayout<integer_t>.size)
                let kr = withUnsafeMutablePointer(to: &info) {
                    $0.withMemoryRebound(to: integer_t.self, capacity: Int(infoCount)) {
                        thread_info(thread, thread_flavor_t(THREAD_EXTENDED_INFO), $0, &infoCount)
                    }
                }
                if kr == KERN_SUCCESS {
                    let seconds = Double(info.pth_user_time + info.pth_system_time) / 1e9
                    live += seconds
                    groups[group(name: threadName(info), isMain: i == 0), default: 0] += seconds
                }
                mach_port_deallocate(task, thread)
            }
            vm_deallocate(task, vm_address_t(UInt(bitPattern: threads)), vm_size_t(Int(count) * MemoryLayout<thread_t>.stride))
        }
        // Time of threads that already exited (Swift pool / GCD threads come and go).
        var basic = mach_task_basic_info_data_t()
        var dead = 0.0
        var basicCount = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info_data_t>.size / MemoryLayout<integer_t>.size)
        if withUnsafeMutablePointer(to: &basic, {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(basicCount)) {
                task_info(task, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &basicCount)
            }
        }) == KERN_SUCCESS {
            dead = Double(basic.user_time.seconds + basic.system_time.seconds)
                + Double(basic.user_time.microseconds + basic.system_time.microseconds) / 1e6
        }
        var vm = task_vm_info_data_t()
        var vmCount = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let vmOK = withUnsafeMutablePointer(to: &vm) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(vmCount)) {
                task_info(task, task_flavor_t(TASK_VM_INFO), $0, &vmCount)
            }
        } == KERN_SUCCESS
        if dead > 0 { groups["завершённые потоки", default: 0] += dead }
        let info = ProcessInfo.processInfo
        return ProcessSample(time: Date(), ticks: mach_continuous_time(), cpuByGroup: groups, cpuTotal: live + dead,
                             threadCount: Int(count), residentBytes: vmOK ? vm.resident_size : basic.resident_size,
                             footprintBytes: vmOK ? vm.phys_footprint : 0, thermalState: info.thermalState,
                             powerSource: powerSource(), lowPowerMode: info.isLowPowerModeEnabled)
    }

    /// CPU% between two samples. Groups whose threads exited in between are clamped at 0.
    public static func delta(from a: ProcessSample, to b: ProcessSample) -> ProcessLoad {
        let seconds = max(1e-6, Double(b.ticks &- a.ticks) * nanosPerTick / 1e9)
        var byGroup: [String: Double] = [:]
        for (name, cpu) in b.cpuByGroup {
            let d = cpu - (a.cpuByGroup[name] ?? 0)
            if d > 0 { byGroup[name] = d / seconds * 100 }
        }
        return ProcessLoad(ticks: b.ticks, time: b.time, cpuPercent: max(0, b.cpuTotal - a.cpuTotal) / seconds * 100,
                           cpuPercentByGroup: byGroup, residentBytes: b.residentBytes, footprintBytes: b.footprintBytes,
                           threadCount: b.threadCount, thermalState: b.thermalState, powerSource: b.powerSource,
                           lowPowerMode: b.lowPowerMode)
    }

    private static let nanosPerTick: Double = {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        return Double(info.numer) / Double(info.denom)
    }()

    private static func threadName(_ info: thread_extended_info_data_t) -> String {
        var name = info.pth_name
        return withUnsafeBytes(of: &name) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
    }

    /// Thread name → display group. Unnamed threads are the Swift concurrency pool / GCD workers.
    static func group(name: String, isMain: Bool) -> String {
        if isMain { return "главный поток" }
        if name.isEmpty { return "пул задач / GCD (без имени)" }
        if name.hasPrefix("com.apple.audio.IOThread") || name.contains("AudioIO") { return "аудио IO (реальное время)" }
        if name.hasPrefix("com.apple.coreml") || name.localizedCaseInsensitiveContains("espresso")
            || name.localizedCaseInsensitiveContains("ane") || name.localizedCaseInsensitiveContains("mps") { return "Core ML / ANE / MPS" }
        if name.hasPrefix("com.apple.NSEventThread") { return "события AppKit" }
        if name.hasPrefix("soroka.") { return name }
        return name
    }

    /// "AC Power" / "Battery Power" / "UPS Power" (IOKit power sources).
    public static func powerSource() -> String {
        guard let blob = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let type = IOPSGetProvidingPowerSourceType(blob)?.takeUnretainedValue() else { return "unknown" }
        switch type as String {
        case kIOPMACPowerKey: return "ac"
        case kIOPMBatteryPowerKey: return "battery"
        case kIOPMUPSPowerKey: return "ups"
        default: return type as String
        }
    }
}

extension ProcessInfo.ThermalState {
    public var name: String {
        switch self {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }
}
