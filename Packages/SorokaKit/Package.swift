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
            "SorokaTelemetry", "SorokaNest",
        ]),
        .executable(name: "soroka-bench", targets: ["SorokaBench"]),
        .executable(name: "soroka-pack", targets: ["SorokaPack"]),
    ],
    targets: [
        .target(name: "SorokaCore", resources: [.process("Resources/Localizable.xcstrings")]),
        .target(name: "SorokaMetrics", dependencies: ["SorokaCore"]),
        .target(name: "SorokaAudio", dependencies: ["SorokaCore", "SorokaMetrics"]),
        // TinyASR (Rust, C API), built by Tools/build_tinyasr.sh from a pinned commit.
        .binaryTarget(name: "CTinyASR", path: "Vendor/CTinyASR.xcframework"),
        .target(name: "SorokaInference", dependencies: ["SorokaCore", "SorokaMetrics", "SorokaAudio", "CTinyASR"],
                // New (non-deprecated) Accelerate BLAS/LAPACK headers.
                cSettings: [.define("ACCELERATE_NEW_LAPACK")],
                swiftSettings: [.unsafeFlags(["-Xcc", "-DACCELERATE_NEW_LAPACK"])]),
        .target(name: "SorokaRouter", dependencies: ["SorokaCore"],
                resources: [.copy("Resources/routing.json"), .process("Resources/Localizable.xcstrings")]),
        .target(name: "SorokaText", dependencies: ["SorokaCore"]),
        // Model host requests (HMAC signer, session configuration) and hex, shared by downloads and telemetry.
        .target(name: "SorokaNest"),
        // Model packs: catalog (packs.json), signed manifest, install plan, encrypted archives, ModelDownloader.
        .target(name: "SorokaDelivery", dependencies: ["SorokaNest"], resources: [.copy("Resources/packs.json"), .process("Resources/Localizable.xcstrings")]),
        // soroka-pack: builds encrypted packs + signed manifest (Tools/pack_models.sh), test installs.
        .executableTarget(name: "SorokaPack", dependencies: ["SorokaDelivery", "SorokaNest"]),
        .target(name: "SorokaInput", dependencies: ["SorokaCore", "SorokaMetrics"]),
        // Opt-in anonymous technical metrics: daily aggregate of PerfRecorder values, sent to the model host.
        .target(name: "SorokaTelemetry", dependencies: ["SorokaMetrics", "SorokaNest"]),
        .target(name: "SorokaPipelines", dependencies: [
            "SorokaCore", "SorokaMetrics", "SorokaAudio", "SorokaInference",
            "SorokaRouter", "SorokaText", "SorokaInput",
        ]),
        .target(name: "SorokaCalls", dependencies: ["SorokaCore", "SorokaMetrics", "SorokaAudio", "SorokaInference", "SorokaText"],
                resources: [.process("Resources/Localizable.xcstrings")]),
        .executableTarget(name: "SorokaBench", dependencies: [
            "SorokaCalls",
            "SorokaCore", "SorokaMetrics", "SorokaAudio", "SorokaInference",
            "SorokaRouter", "SorokaText", "SorokaPipelines",
        ]),
        .testTarget(name: "SorokaKitTests", dependencies: [
            "SorokaCore", "SorokaMetrics", "SorokaAudio", "SorokaInference",
            "SorokaRouter", "SorokaText", "SorokaPipelines", "SorokaCalls", "SorokaInput",
            "SorokaDelivery", "SorokaTelemetry", "SorokaNest",
        ]),
    ],
    swiftLanguageModes: [.v6]
)
