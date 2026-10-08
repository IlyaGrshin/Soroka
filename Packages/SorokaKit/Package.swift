// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "SorokaKit",
    // User-facing messages (errors, speaker labels, export headings, routing names) are written in Russian and
    // translated in each target's Resources/Localizable.xcstrings; logs and `description` stay English.
    defaultLocalization: "ru",
    platforms: [.macOS("15.0")],
    products: [
        .library(name: "SorokaKit", targets: [
            "SorokaCore", "SorokaMetrics", "SorokaAudio", "SorokaInference",
            "SorokaRouter", "SorokaText", "SorokaInput", "SorokaPipelines", "SorokaCalls", "SorokaDelivery",
            "SorokaTelemetry",
        ]),
        .executable(name: "soroka-bench", targets: ["SorokaBench"]),
        .executable(name: "soroka-pack", targets: ["SorokaPack"]),
    ],
    targets: [
        .target(name: "SorokaCore", resources: [.process("Resources/Localizable.xcstrings")]),
        .target(name: "SorokaMetrics", dependencies: ["SorokaCore"]),
        .target(name: "SorokaAudio", dependencies: ["SorokaCore", "SorokaMetrics"]),
        .target(name: "SorokaInference", dependencies: ["SorokaCore", "SorokaMetrics", "SorokaAudio"],
                // New (non-deprecated) Accelerate BLAS/LAPACK headers.
                cSettings: [.define("ACCELERATE_NEW_LAPACK")],
                swiftSettings: [.unsafeFlags(["-Xcc", "-DACCELERATE_NEW_LAPACK"])]),
        // Bench-only reference models (not in the SorokaKit product, so not in the app): pyannote, LS-EEND, the
        // embedding live labeller, Whisper — historical comparisons in soroka-bench.
        .target(name: "SorokaReference", dependencies: ["SorokaCore", "SorokaMetrics", "SorokaAudio", "SorokaInference"],
                cSettings: [.define("ACCELERATE_NEW_LAPACK")],
                swiftSettings: [.unsafeFlags(["-Xcc", "-DACCELERATE_NEW_LAPACK"])]),
        .target(name: "SorokaRouter", dependencies: ["SorokaCore"],
                resources: [.copy("Resources/routing.json"), .process("Resources/Localizable.xcstrings")]),
        .target(name: "SorokaText", dependencies: ["SorokaCore"]),
        // Model packs: catalog (packs.json), signed manifest, install plan, encrypted archives, ModelDownloader.
        .target(name: "SorokaDelivery", resources: [.copy("Resources/packs.json"), .process("Resources/Localizable.xcstrings")]),
        // soroka-pack: builds encrypted packs + signed manifest (Tools/pack_models.sh), test installs.
        .executableTarget(name: "SorokaPack", dependencies: ["SorokaDelivery"]),
        .target(name: "SorokaInput", dependencies: ["SorokaCore", "SorokaMetrics"]),
        // Opt-in anonymous technical metrics: daily aggregate of PerfRecorder values, sent to the model host.
        .target(name: "SorokaTelemetry", dependencies: ["SorokaMetrics"]),
        .target(name: "SorokaPipelines", dependencies: [
            "SorokaCore", "SorokaMetrics", "SorokaAudio", "SorokaInference",
            "SorokaRouter", "SorokaText", "SorokaInput",
        ]),
        .target(name: "SorokaCalls", dependencies: ["SorokaCore", "SorokaMetrics", "SorokaAudio", "SorokaInference", "SorokaText"],
                resources: [.process("Resources/Localizable.xcstrings")]),
        .executableTarget(name: "SorokaBench", dependencies: [
            "SorokaCalls",
            "SorokaCore", "SorokaMetrics", "SorokaAudio", "SorokaInference",
            "SorokaRouter", "SorokaText", "SorokaPipelines", "SorokaReference",
        ]),
        .testTarget(name: "SorokaKitTests", dependencies: [
            "SorokaCore", "SorokaMetrics", "SorokaAudio", "SorokaInference",
            "SorokaRouter", "SorokaText", "SorokaPipelines", "SorokaCalls", "SorokaInput", "SorokaReference",
            "SorokaDelivery", "SorokaTelemetry",
        ]),
    ],
    swiftLanguageModes: [.v6]
)
