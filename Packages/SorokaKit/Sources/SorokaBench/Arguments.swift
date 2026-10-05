import Foundation

/// Minimal `--key value` / `--flag` parser; the bench has few options and no dependencies.
struct Arguments {
    let command: String
    private var values: [String: String] = [:]

    init(_ argv: [String]) {
        command = argv.dropFirst().first ?? "help"
        var i = 2
        while i < argv.count {
            let arg = argv[i]
            if arg.hasPrefix("--") {
                let key = String(arg.dropFirst(2))
                if i + 1 < argv.count, !argv[i + 1].hasPrefix("--") {
                    values[key] = argv[i + 1]
                    i += 2
                } else {
                    values[key] = "true"
                    i += 1
                }
            } else {
                i += 1
            }
        }
    }

    func string(_ key: String) -> String? { values[key] }
    func string(_ key: String, default value: String) -> String { values[key] ?? value }
    func int(_ key: String, default value: Int) -> Int { values[key].flatMap(Int.init) ?? value }
    func double(_ key: String, default value: Double) -> Double { values[key].flatMap(Double.init) ?? value }
    func flag(_ key: String) -> Bool { values[key] == "true" }

    func require(_ key: String) throws -> String {
        guard let v = values[key] else { throw BenchError.missingArgument(key) }
        return v
    }
}

enum BenchError: Error, CustomStringConvertible {
    case missingArgument(String)
    case unknownEngine(String)

    var description: String {
        switch self {
        case .missingArgument(let k): "missing --\(k)"
        case .unknownEngine(let e): "unknown engine \(e)"
        }
    }
}
