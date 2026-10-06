import Synchronization

/// Single-producer / single-consumer lock-free ring buffer of Float samples.
/// The producer is the real-time audio thread: `write` never allocates, locks or blocks.
public final class AudioRingBuffer: @unchecked Sendable {
    private let storage: UnsafeMutablePointer<Float>
    public let capacity: Int
    /// Total samples ever written / read; positions are taken modulo `capacity`.
    private let written = Atomic<Int>(0)
    private let read = Atomic<Int>(0)

    public init(capacity: Int) {
        precondition(capacity > 0)
        self.capacity = capacity
        storage = .allocate(capacity: capacity)
        storage.initialize(repeating: 0, count: capacity)
    }

    deinit { storage.deallocate() }

    public var totalWritten: Int { written.load(ordering: .acquiring) }

    /// Producer side. If the consumer falls behind by more than `capacity`, oldest samples are overwritten
    /// (the read cursor is advanced lazily by the consumer).
    public func write(_ samples: UnsafeBufferPointer<Float>) {
        guard let base = samples.baseAddress, !samples.isEmpty else { return }
        var w = written.load(ordering: .relaxed)
        var remaining = samples.count
        var src = base
        if remaining > capacity {
            src += remaining - capacity
            w += remaining - capacity
            remaining = capacity
        }
        while remaining > 0 {
            let index = w % capacity
            let n = min(remaining, capacity - index)
            (storage + index).update(from: src, count: n)
            src += n
            w += n
            remaining -= n
        }
        written.store(w, ordering: .releasing)
    }

    /// Consumer side: copies all unread samples (at most `capacity`).
    public func readAvailable() -> [Float] {
        let w = written.load(ordering: .acquiring)
        var r = read.load(ordering: .relaxed)
        if w - r > capacity { r = w - capacity }
        let count = w - r
        guard count > 0 else { return [] }
        let out = copy(from: r, count: count)
        read.store(w, ordering: .releasing)
        return out
    }

    /// Consumer side without allocation: moves up to `buffer.count` unread samples into `buffer`, rounded down to a
    /// multiple of `multiple` (whole interleaved frames); the rest stays unread. Returns the number copied.
    public func read(into buffer: UnsafeMutableBufferPointer<Float>, multiple: Int = 1) -> Int {
        guard let base = buffer.baseAddress else { return 0 }
        let w = written.load(ordering: .acquiring)
        var r = read.load(ordering: .relaxed)
        if w - r > capacity { r = w - capacity }
        var count = min(w - r, buffer.count)
        count -= count % max(multiple, 1)
        guard count > 0 else { return 0 }
        var copied = 0
        var p = r
        while copied < count {
            let index = p % capacity
            let n = min(count - copied, capacity - index)
            (base + copied).update(from: storage + index, count: n)
            copied += n
            p += n
        }
        read.store(r + count, ordering: .releasing)
        return count
    }

    /// Copies the most recent `count` samples without consuming them (used for pre-roll).
    public func latest(_ count: Int) -> [Float] {
        let w = written.load(ordering: .acquiring)
        let n = min(count, min(w, capacity))
        return copy(from: w - n, count: n)
    }

    /// Marks everything written so far as consumed.
    public func skipToEnd() {
        read.store(written.load(ordering: .acquiring), ordering: .releasing)
    }

    private func copy(from position: Int, count: Int) -> [Float] {
        [Float](unsafeUninitializedCapacity: count) { buffer, initialized in
            var copied = 0
            var p = position
            while copied < count {
                let index = p % capacity
                let n = min(count - copied, capacity - index)
                (buffer.baseAddress! + copied).initialize(from: storage + index, count: n)
                copied += n
                p += n
            }
            initialized = count
        }
    }
}
