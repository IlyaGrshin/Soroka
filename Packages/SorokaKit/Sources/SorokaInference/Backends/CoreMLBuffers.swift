import CoreML
import Foundation
import SorokaCore

/// Helpers of the Core ML step sessions (`CoreMLRNNTStep`, `CoreMLSileroStep`, `CoreMLTransducerStep`): preallocated,
/// contiguous `MLMultiArray`s written and read in place.
enum CoreMLBuffers {
    /// A zero-filled array.
    static func zeros(_ shape: [Int], _ type: MLMultiArrayDataType) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: type)
        fill(array, 0)
        return array
    }

    static func fill(_ array: MLMultiArray, _ value: Float) {
        array.withUnsafeMutableBytes { raw, _ in
            switch array.dataType {
            case .float16: raw.bindMemory(to: Float16.self).update(repeating: Float16(value))
            case .int32: raw.bindMemory(to: Int32.self).update(repeating: Int32(value))
            default: raw.bindMemory(to: Float.self).update(repeating: value)
            }
        }
    }

    /// Writes Float values into the first `values.count` elements, converted to the array's element type (step
    /// inputs, and `CoreMLRunner`'s Float32 path through `IOBuffers.write`).
    static func write(_ values: ArraySlice<Float>, into array: MLMultiArray) {
        values.withUnsafeBufferPointer { source in
            array.withUnsafeMutableBytes { raw, _ in
                switch array.dataType {
                case .float16:
                    let out = raw.bindMemory(to: Float16.self)
                    for i in source.indices { out[i] = Float16(source[i]) }
                case .int32:
                    let out = raw.bindMemory(to: Int32.self)
                    for i in source.indices { out[i] = Int32(source[i]) }
                default:
                    let out = raw.bindMemory(to: Float.self)
                    for i in source.indices { out[i] = source[i] }
                }
            }
        }
    }

    /// Copies raw elements between two arrays of the same type and element count.
    static func copy(_ source: MLMultiArray, into target: MLMultiArray) {
        precondition(source.dataType == target.dataType && source.count == target.count)
        source.withUnsafeBytes { src in
            target.withUnsafeMutableBytes { dst, _ in dst.copyMemory(from: UnsafeRawBufferPointer(rebasing: src.prefix(dst.count))) }
        }
    }

    /// Core ML writes into the output backing; if it handed back another array, copy it there.
    static func settle(_ result: MLFeatureProvider, _ name: String, into backing: MLMultiArray) throws {
        guard let array = result.featureValue(for: name)?.multiArrayValue else {
            throw SorokaError.invalidModel("missing output '\(name)'")
        }
        guard array !== backing else { return }
        write(CoreMLRunner.floats(from: array)[...], into: backing)
    }

    /// The first `count` elements of a float16 array as Float.
    static func floats16(_ array: MLMultiArray, count: Int) -> [Float] {
        array.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Float16.self)
            return (0..<count).map { Float(p[$0]) }
        }
    }
}
