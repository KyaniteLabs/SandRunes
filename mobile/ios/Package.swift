// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SandruneKit",
    platforms: [
        .iOS(.v16)
    ],
    products: [
        .library(
            name: "SandruneKit",
            targets: ["SandruneKit"]
        )
    ],
    targets: [
        .binaryTarget(
            name: "Sandrune",
            path: "build/Sandrune.xcframework"
        ),
        .target(
            name: "SandruneKit",
            dependencies: ["Sandrune"],
            path: "Sources/SandruneKit",
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("Network"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalKit"),
                .linkedFramework("AVFAudio"),
                .linkedFramework("Speech"),
                .linkedFramework("Accelerate"),
                .linkedLibrary("c++")
            ]
        ),
        .testTarget(
            name: "SandruneKitTests",
            dependencies: ["SandruneKit"],
            path: "Tests/SandruneKitTests"
        )
    ]
)
