import Foundation
import SorokaDelivery

/// A fresh directory `<tmp>/<prefix>-<UUID>` for one test, created at once and removed with the object. Hold it for
/// the whole test (a local `let`, or a stored property of the suite: Swift Testing makes a suite instance per test).
final class TemporaryDirectory: Sendable {
    let url: URL

    init(_ prefix: String = "soroka-test") {
        url = FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }

    deinit { try? FileManager.default.removeItem(at: url) }

    func appending(path: String) -> URL { url.appending(path: path) }
}

/// A manifest pack: its `coreml` variant (what this app installs) has `version`, one file and an archive of 110 bytes;
/// the legacy base (Core AI, for apps up to 0.2.3) has another version and an `.aimodel`.
func fixturePack(_ id: String, version: String = "v1", languages: [String] = [], required: Bool = false,
                 minApp: String = "0.1.0") -> PackManifest.Pack {
    let variant = PackManifest.Variant(
        version: version, installedBytes: 100, files: [.init(path: "\(id).mlmodelc", size: 100)],
        archive: .init(size: 110, parts: [.init(path: "packs/\(version)/\(id).coreml.aea.000", size: 110, sha256: "")]),
        minAppVersion: minApp)
    return PackManifest.Pack(id: id, title: id, languages: languages, required: required, version: "legacy-\(version)",
                             minAppVersion: "0.1.0", installedBytes: 90, files: [.init(path: "\(id).aimodel", size: 90)],
                             archive: .init(size: 95, parts: [.init(path: "packs/legacy/\(id).aea.000", size: 95, sha256: "")]),
                             runtimes: [PackManifest.runtime: variant])
}
