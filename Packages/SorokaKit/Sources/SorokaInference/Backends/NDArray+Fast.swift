import CoreAI

@available(macOS 27, *)
extension NDArray {
    /// Contiguous NDArray filled with one memcpy. `NDArray(scalars:shape:)` copies element by element through a
    /// generic Sequence (~35 ns/element: 155 ms for Whisper's 4.6 M-element KV cache).
    public static func copying<T: BitwiseCopyable>(_ values: [T], shape: [Int], scalarType: ScalarType) -> NDArray {
        var array = NDArray(shape: shape, scalarType: scalarType)
        array.overwrite(with: values)
        return array
    }

    /// Overwrites the contents (element count and type must match) with one memcpy.
    public mutating func overwrite<T: BitwiseCopyable>(with values: [T]) {
        let view = mutableView(as: T.self)
        guard var span = view.contiguousElements else { preconditionFailure("non-contiguous NDArray") }
        precondition(span.count == values.count, "element count \(values.count) ≠ \(span.count)")
        span.withUnsafeMutableBufferPointer { dst in
            values.withUnsafeBufferPointer { src in dst.baseAddress!.update(from: src.baseAddress!, count: src.count) }
        }
    }
}
