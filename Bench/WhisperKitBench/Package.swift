// swift-tools-version: 6.0
// Reference baseline only (bench): Argmax WhisperKit (Core ML, ANE) — kept out of SorokaKit/the app.
import PackageDescription

let package = Package(
    name: "WhisperKitBench",
    platforms: [.macOS(.v14)],
    dependencies: [.package(url: "https://github.com/argmaxinc/WhisperKit", from: "1.0.0")],
    targets: [
        .executableTarget(name: "WhisperKitBench", dependencies: [.product(name: "WhisperKit", package: "WhisperKit")]),
    ]
)
