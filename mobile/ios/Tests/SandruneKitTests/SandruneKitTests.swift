import Foundation
import XCTest
@testable import SandruneKit

private final class MockSandruneBackend: SandruneNativeBackend, @unchecked Sendable {
    private let lock = NSLock()
    var nextBudget: SandruneMemoryBudget
    var shouldRejectOOM: Bool = false
    var generatedOutput: String = "Sandrune Metal iOS response"
    var initCount: Int = 0
    var freeCount: Int = 0
    var lastEngramPath: String?

    init(budget: SandruneMemoryBudget) {
        self.nextBudget = budget
    }

    func queryMemoryBudget(
        modelPath: String?,
        contextSize: UInt32,
        safetyHeadroomBytes: UInt64,
        kvBytesPerToken: UInt64
    ) throws -> SandruneMemoryBudget {
        lock.lock()
        defer { lock.unlock() }
        return nextBudget
    }

    func initializeContext(
        modelPath: String,
        engramPath: String?,
        contextSize: UInt32,
        safetyHeadroomBytes: UInt64,
        kvBytesPerToken: UInt64
    ) throws -> (handle: OpaquePointer, budget: SandruneMemoryBudget) {
        lock.lock()
        defer { lock.unlock() }
        lastEngramPath = engramPath
        if shouldRejectOOM || !nextBudget.fitsInBudget {
            throw SandruneError.oomHeadroomExceeded(
                requiredBytes: nextBudget.estimatedTotalBytes,
                availableBytes: nextBudget.effectiveLimitBytes,
                safetyHeadroomBytes: nextBudget.safetyHeadroomBytes
            )
        }
        initCount += 1
        let fakeHandle = OpaquePointer(bitPattern: 0x1000 + initCount * 16)!
        return (fakeHandle, nextBudget)
    }

    func generateText(
        handle: OpaquePointer,
        prompt: String,
        maxTokens: Int32,
        temperature: Float,
        topP: Float
    ) throws -> String {
        lock.lock()
        defer { lock.unlock() }
        return "\(generatedOutput): \(prompt) (\(maxTokens))"
    }

    func freeContext(_ handle: OpaquePointer) {
        lock.lock()
        defer { lock.unlock() }
        freeCount += 1
    }
}

final class SandruneKitTests: XCTestCase {
    func testJetsamBudgetFitsWhenUnderEffectiveLimit() {
        let gib: UInt64 = 1024 * 1024 * 1024
        let mib: UInt64 = 1024 * 1024
        let budget = SandruneMemoryBudget.evaluate(
            modelBytes: 2 * gib,
            contextSize: 2048,
            kvBytesPerToken: 128 * 1024,
            safetyHeadroomBytes: 512 * mib,
            physicalMemoryBytes: 6 * gib,
            jetsamAvailableBytes: 3 * gib,
            metalRecommendedMaxWorkingSetBytes: 4 * gib
        )

        XCTAssertEqual(budget.effectiveLimitBytes, 3 * gib)
        XCTAssertEqual(budget.estimatedKVCacheBytes, 256 * mib)
        XCTAssertEqual(budget.estimatedTotalBytes, 2 * gib + 256 * mib + 512 * mib)
        XCTAssertTrue(budget.fitsInBudget)
    }

    func testJetsamBudgetRejectsWhenHeadroomViolated() {
        let gib: UInt64 = 1024 * 1024 * 1024
        let mib: UInt64 = 1024 * 1024
        let budget = SandruneMemoryBudget.evaluate(
            modelBytes: 3 * gib,
            contextSize: 2048,
            kvBytesPerToken: 128 * 1024,
            safetyHeadroomBytes: 512 * mib,
            physicalMemoryBytes: 6 * gib,
            jetsamAvailableBytes: 3 * gib + 256 * mib,
            metalRecommendedMaxWorkingSetBytes: 4 * gib
        )

        XCTAssertFalse(budget.fitsInBudget)
        XCTAssertGreaterThan(budget.estimatedTotalBytes, budget.effectiveLimitBytes)
    }

    func testJetsamBudgetSimulatorFallbackWhenJetsamZero() {
        let gib: UInt64 = 1024 * 1024 * 1024
        let budgetMetal = SandruneMemoryBudget.evaluate(
            modelBytes: gib,
            contextSize: 1024,
            kvBytesPerToken: 128 * 1024,
            safetyHeadroomBytes: 512 * 1024 * 1024,
            physicalMemoryBytes: 8 * gib,
            jetsamAvailableBytes: 0,
            metalRecommendedMaxWorkingSetBytes: 4 * gib
        )
        XCTAssertEqual(budgetMetal.effectiveLimitBytes, 4 * gib)
        XCTAssertTrue(budgetMetal.fitsInBudget)

        let budgetPhysical = SandruneMemoryBudget.evaluate(
            modelBytes: gib,
            contextSize: 1024,
            kvBytesPerToken: 128 * 1024,
            safetyHeadroomBytes: 512 * 1024 * 1024,
            physicalMemoryBytes: 10 * gib,
            jetsamAvailableBytes: 0,
            metalRecommendedMaxWorkingSetBytes: 0
        )
        XCTAssertEqual(budgetPhysical.effectiveLimitBytes, 6 * gib)
        XCTAssertTrue(budgetPhysical.fitsInBudget)
    }

    func testJetsamBudgetOverflowSaturatesSafely() {
        let budget = SandruneMemoryBudget.evaluate(
            modelBytes: UInt64.max - 1024,
            contextSize: 4096,
            kvBytesPerToken: 128 * 1024,
            safetyHeadroomBytes: 512 * 1024 * 1024,
            physicalMemoryBytes: 8 * 1024 * 1024 * 1024,
            jetsamAvailableBytes: 4 * 1024 * 1024 * 1024,
            metalRecommendedMaxWorkingSetBytes: 4 * 1024 * 1024 * 1024
        )
        XCTAssertEqual(budget.estimatedTotalBytes, UInt64.max)
        XCTAssertFalse(budget.fitsInBudget)
    }

    func testErrorContractsLocalizedDescriptions() {
        let cases: [SandruneError] = [
            .invalidArgument("bad arg"),
            .fileNotFound(URL(fileURLWithPath: "/tmp/missing.gguf")),
            .oomHeadroomExceeded(requiredBytes: 4096, availableBytes: 2048, safetyHeadroomBytes: 512),
            .modelLoadFailed(statusCode: -4, message: "load error"),
            .contextInitFailed(statusCode: -5, message: "ctx error"),
            .tokenizeFailed(statusCode: -6, message: "tok error"),
            .decodeFailed(statusCode: -7, message: "decode error"),
            .bufferTooSmall(requiredBytes: 8192),
            .modelNotLoaded,
            .backendUnavailable,
            .internalError(statusCode: -9, message: "internal")
        ]
        for err in cases {
            XCTAssertNotNil(err.errorDescription)
            XCTAssertFalse(err.errorDescription!.isEmpty)
        }
    }

    func testEngineLifecycleLoadGenerateUnloadAndDeinit() async throws {
        let gib: UInt64 = 1024 * 1024 * 1024
        let fitBudget = SandruneMemoryBudget.evaluate(
            modelBytes: gib,
            contextSize: 2048,
            kvBytesPerToken: 128 * 1024,
            safetyHeadroomBytes: 512 * 1024 * 1024,
            physicalMemoryBytes: 6 * gib,
            jetsamAvailableBytes: 3 * gib,
            metalRecommendedMaxWorkingSetBytes: 3 * gib
        )
        let mock = MockSandruneBackend(budget: fitBudget)

        var engine: SandruneEngine? = SandruneEngine(backend: mock)

        let avail = await engine!.availableMemoryBytes()
        XCTAssertEqual(avail, 3 * gib)

        do {
            _ = try await engine!.generate(prompt: "hello", maxTokens: 16)
            XCTFail("Expected modelNotLoaded before load")
        } catch let err as SandruneError {
            XCTAssertEqual(err, .modelNotLoaded)
        }

        let modelURL = URL(fileURLWithPath: "/tmp/test-model.gguf")
        let engramURL = URL(fileURLWithPath: "/tmp/test-engram.keng")
        let loadedBudget = try await engine!.load(modelURL: modelURL, contextSize: 2048, engramURL: engramURL)
        XCTAssertTrue(loadedBudget.fitsInBudget)
        let isLoaded = await engine!.isLoaded
        XCTAssertTrue(isLoaded)
        XCTAssertEqual(mock.lastEngramPath, "/tmp/test-engram.keng")

        let text = try await engine!.generate(prompt: "hi", maxTokens: 32)
        XCTAssertTrue(text.contains("hi"))

        await engine!.unload()
        let loadedAfterUnload = await engine!.isLoaded
        XCTAssertFalse(loadedAfterUnload)
        XCTAssertEqual(mock.freeCount, 1)

        // Re-load and let deinit perform automatic cleanup.
        _ = try await engine!.load(modelURL: modelURL, contextSize: 2048, engramURL: nil)
        XCTAssertEqual(mock.initCount, 2)
        engine = nil

        XCTAssertEqual(mock.freeCount, 2)
    }

    func testEngineLoadRejectsOOMHeadroom() async {
        let gib: UInt64 = 1024 * 1024 * 1024
        let oomBudget = SandruneMemoryBudget.evaluate(
            modelBytes: 4 * gib,
            contextSize: 2048,
            kvBytesPerToken: 128 * 1024,
            safetyHeadroomBytes: 512 * 1024 * 1024,
            physicalMemoryBytes: 6 * gib,
            jetsamAvailableBytes: 3 * gib,
            metalRecommendedMaxWorkingSetBytes: 3 * gib
        )
        let mock = MockSandruneBackend(budget: oomBudget)
        let engine = SandruneEngine(backend: mock)

        do {
            _ = try await engine.load(modelURL: URL(fileURLWithPath: "/tmp/too-big.gguf"), contextSize: 2048)
            XCTFail("Expected oomHeadroomExceeded error")
        } catch let err as SandruneError {
            guard case .oomHeadroomExceeded(let req, let avail, let headroom) = err else {
                XCTFail("Unexpected error: \(err)")
                return
            }
            XCTAssertEqual(req, oomBudget.estimatedTotalBytes)
            XCTAssertEqual(avail, oomBudget.effectiveLimitBytes)
            XCTAssertEqual(headroom, oomBudget.safetyHeadroomBytes)
        } catch {
            XCTFail("Unexpected non-SandruneError: \(error)")
        }

        let loaded = await engine.isLoaded
        XCTAssertFalse(loaded)
        XCTAssertEqual(mock.initCount, 0)
    }

    func testSilicaPaletteTokensAndChladniModes() {
        XCTAssertEqual(SilicaHexPalette.dark.backgroundHex, "#0E1013")
        XCTAssertEqual(SilicaHexPalette.dark.surfaceHex, "#15181E")
        XCTAssertEqual(SilicaHexPalette.dark.accentCopperHex, "#D48454")
        XCTAssertEqual(SilicaHexPalette.dark.roofVerifiedHex, "#39B980")
        XCTAssertEqual(SilicaHexPalette.dark.slcAmberHex, "#E2A441")

        XCTAssertEqual(SilicaHexPalette.light.backgroundHex, "#F6F4EF")
        XCTAssertEqual(SilicaHexPalette.light.surfaceHex, "#FFFFFF")
        XCTAssertEqual(SilicaHexPalette.light.accentCopperHex, "#B25E31")
        XCTAssertEqual(SilicaHexPalette.light.roofVerifiedHex, "#167F53")
        XCTAssertEqual(SilicaHexPalette.light.slcAmberHex, "#E2A441")

        XCTAssertEqual(ChladniMode.canonicalModes.count, 4)
        XCTAssertEqual(ChladniMode.mode(at: 0), ChladniMode(m: 2, n: 3))
        XCTAssertEqual(ChladniMode.mode(at: 1), ChladniMode(m: 3, n: 5))
        XCTAssertEqual(ChladniMode.mode(at: 2), ChladniMode(m: 4, n: 5))
        XCTAssertEqual(ChladniMode.mode(at: 3), ChladniMode(m: 3, n: 7))
        XCTAssertEqual(ChladniMode.mode(at: 4), ChladniMode(m: 2, n: 3))
        XCTAssertEqual(ChladniMode.mode(at: -1), ChladniMode(m: 3, n: 7))

        let amp = ChladniFieldMath.amplitude(
            nx: 0.25,
            ny: -0.4,
            mode: ChladniMode(m: 3, n: 5),
            phase: ChladniFieldMath.staticPhase
        )
        XCTAssertGreaterThanOrEqual(amp, 0.0)
        XCTAssertLessThanOrEqual(amp, 2.0)
    }

    func testSiliconRoofMetricsVernierAndSLCHonesty() {
        let dramMetrics = SiliconRoofMetrics(
            deviceName: "Apple Silicon",
            kernelName: "f16",
            roofPercent: 99.7,
            bandwidthGBs: 84.6,
            dramReferenceGBs: 84.9,
            tokensPerSecond: 42.5,
            isSLCCacheAssisted: false,
            thermalLevel: .nominal
        )
        XCTAssertEqual(dramMetrics.verdict, .floorCleared)
        XCTAssertEqual(dramMetrics.memoryPathBadge, "DRAM")
        XCTAssertEqual(dramMetrics.vernierFraction, 0.85, accuracy: 1e-6)
        XCTAssertEqual(dramMetrics.marginAboveFloor ?? 0.0, 0.7, accuracy: 1e-6)
        XCTAssertEqual(dramMetrics.marginToGoal ?? 0.0, 0.2, accuracy: 1e-6)

        let goalMetrics = SiliconRoofMetrics(
            deviceName: "Apple Silicon",
            kernelName: "f16",
            roofPercent: 99.9,
            bandwidthGBs: 84.8,
            isSLCCacheAssisted: false
        )
        XCTAssertEqual(goalMetrics.verdict, .goalReached)
        XCTAssertEqual(goalMetrics.vernierFraction, 0.95, accuracy: 1e-6)

        let slcMetrics = SiliconRoofMetrics(
            deviceName: "Apple M4",
            kernelName: "q4_0",
            roofPercent: nil,
            bandwidthGBs: 110.3,
            dramReferenceGBs: 106.5,
            isSLCCacheAssisted: true
        )
        XCTAssertEqual(slcMetrics.verdict, .cacheAssisted)
        XCTAssertEqual(slcMetrics.memoryPathBadge, "*SLC")
        XCTAssertEqual(slcMetrics.vernierFraction, 0.0, accuracy: 1e-6)
    }

#if canImport(SwiftUI)
    @MainActor
    func testViewModelClearsLoadedModelIDWhenReplacementLoadFails() async {
        let gib: UInt64 = 1024 * 1024 * 1024
        let fitBudget = SandruneMemoryBudget.evaluate(
            modelBytes: gib,
            contextSize: 2048,
            kvBytesPerToken: 128 * 1024,
            safetyHeadroomBytes: 512 * 1024 * 1024,
            physicalMemoryBytes: 6 * gib,
            jetsamAvailableBytes: 3 * gib,
            metalRecommendedMaxWorkingSetBytes: 3 * gib
        )
        let mock = MockSandruneBackend(budget: fitBudget)
        let engine = SandruneEngine(backend: mock)

        let modelA = SandruneModelItem(
            id: "model-a",
            name: "ModelA",
            parameterScale: "4B",
            quantFormat: "Q4_K",
            sizeGiB: 2.0,
            fileURL: URL(fileURLWithPath: "/tmp/model-a.gguf")
        )
        let modelB = SandruneModelItem(
            id: "model-b",
            name: "ModelB",
            parameterScale: "7B",
            quantFormat: "Q4_K",
            sizeGiB: 4.0,
            fileURL: URL(fileURLWithPath: "/tmp/model-b.gguf")
        )
        let vm = SandruneMobileViewModel(engine: engine, models: [modelA, modelB])

        await vm.loadModel(modelA)
        XCTAssertEqual(vm.loadedModelID, "model-a")
        XCTAssertNil(vm.statusError)
        let loadedBefore = await engine.isLoaded
        XCTAssertTrue(loadedBefore)

        // Replacement load fails after SandruneEngine unloads the prior handle.
        mock.shouldRejectOOM = true
        await vm.loadModel(modelB)
        XCTAssertNil(vm.loadedModelID)
        XCTAssertNotNil(vm.statusError)
        XCTAssertFalse(vm.isLoadingModel)
        let loadedAfter = await engine.isLoaded
        XCTAssertFalse(loadedAfter)
    }

    @MainActor
    func testImportLocalModelAcceptsValidGGUFMagicAndPopulatesCatalog() async throws {
        let fm = FileManager.default
        let workDir = fm.temporaryDirectory.appendingPathComponent("sandrune-import-ok-\(UUID().uuidString)", isDirectory: true)
        let stagingDir = workDir.appendingPathComponent("staged", isDirectory: true)
        try fm.createDirectory(at: workDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: workDir) }

        let srcURL = workDir.appendingPathComponent("Qwen3-4B-Q4_K.GGUF")
        let ggufBytes = Data([0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04])
        try ggufBytes.write(to: srcURL)
        let symURL = workDir.appendingPathComponent("Qwen3-4B-Sym.gguf")
        try fm.createSymbolicLink(at: symURL, withDestinationURL: srcURL)

        let vm = SandruneMobileViewModel(
            models: SandruneModelItem.sampleCatalog,
            modelsDirectory: stagingDir
        )

        let imported = await vm.importLocalModel(from: symURL)
        XCTAssertNotNil(imported)
        XCTAssertNil(vm.statusError)
        XCTAssertNotNil(imported?.fileURL)
        if let stagedURL = imported?.fileURL {
            XCTAssertTrue(fm.fileExists(atPath: stagedURL.path))
            XCTAssertEqual(stagedURL.lastPathComponent, "Qwen3-4B-Sym.gguf")
            let vals = try stagedURL.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            XCTAssertEqual(vals.isRegularFile, true)
            XCTAssertNotEqual(vals.isSymbolicLink, true)
            let stagedHeader = try SandruneModelItem.readGGUFMagicHeader(from: stagedURL)
            XCTAssertTrue(SandruneModelItem.validateGGUFMagic(stagedHeader))
        }
        XCTAssertEqual(vm.selectedModelID, imported?.id)
        XCTAssertTrue(vm.models.contains(where: { $0.id == imported?.id && $0.fileURL != nil }))

        // Reimporting a currently loaded model is rejected until unloaded.
        vm.loadedModelID = imported?.id
        let blocked = await vm.importLocalModel(from: symURL)
        XCTAssertNil(blocked)
        XCTAssertTrue(vm.statusError?.lowercased().contains("unload") == true)

        // Fresh view model rediscovers persisted staged models across restarts.
        let restartedVM = SandruneMobileViewModel(
            models: SandruneModelItem.sampleCatalog,
            modelsDirectory: stagingDir
        )
        await restartedVM.loadPersistedModels()
        XCTAssertTrue(restartedVM.models.contains(where: { $0.id == imported?.id && $0.fileURL != nil }))

        // Sample catalog entries remain fail-closed with fileURL == nil.
        for sample in SandruneModelItem.sampleCatalog {
            let match = vm.models.first(where: { $0.id == sample.id })
            XCTAssertNotNil(match)
            XCTAssertNil(match?.fileURL)
        }
    }

    @MainActor
    func testImportLocalModelRejectsInvalidGGUFMagicBytes() async throws {
        let fm = FileManager.default
        let workDir = fm.temporaryDirectory.appendingPathComponent("sandrune-import-bad-\(UUID().uuidString)", isDirectory: true)
        let stagingDir = workDir.appendingPathComponent("staged", isDirectory: true)
        try fm.createDirectory(at: workDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: workDir) }

        let badMagicURL = workDir.appendingPathComponent("fake-model.gguf")
        try Data("NOT_GGUF_PAYLOAD".utf8).write(to: badMagicURL)

        let badExtURL = workDir.appendingPathComponent("weights.bin")
        try Data([0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00]).write(to: badExtURL)

        let vm = SandruneMobileViewModel(
            models: SandruneModelItem.sampleCatalog,
            modelsDirectory: stagingDir
        )

        let rejectedMagic = await vm.importLocalModel(from: badMagicURL)
        XCTAssertNil(rejectedMagic)
        XCTAssertNotNil(vm.statusError)
        XCTAssertTrue(vm.statusError?.lowercased().contains("magic") == true)
        XCTAssertEqual(vm.models, SandruneModelItem.sampleCatalog)
        XCTAssertFalse(fm.fileExists(atPath: stagingDir.path))

        let rejectedExt = await vm.importLocalModel(from: badExtURL)
        XCTAssertNil(rejectedExt)
        XCTAssertNotNil(vm.statusError)
        XCTAssertTrue(vm.statusError?.lowercased().contains(".gguf") == true)
        XCTAssertEqual(vm.models, SandruneModelItem.sampleCatalog)
    }

    @MainActor
    func testImportLocalModelRejectsPathTraversalAndBadFilenames() async throws {
        let badNames = [
            "../escape.gguf",
            "..hidden.gguf",
            "sub/model.gguf",
            "sub\\model.gguf",
            "bad\u{0001}model.gguf",
            ".gguf",
            "   ",
            "model.bin"
        ]
        for badName in badNames {
            XCTAssertThrowsError(try SandruneModelItem.sanitizeImportedFilename(badName), "Expected rejection for \(badName)")
        }

        let fm = FileManager.default
        let workDir = fm.temporaryDirectory.appendingPathComponent("sandrune-import-trav-\(UUID().uuidString)", isDirectory: true)
        let nestedDir = workDir.appendingPathComponent("nested", isDirectory: true)
        let stagingDir = workDir.appendingPathComponent("staged", isDirectory: true)
        try fm.createDirectory(at: nestedDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: workDir) }

        // Place valid GGUF files on disk so rejection proves path/filename validation, not missing-file IO failure.
        let validBytes = Data([0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00])
        try validBytes.write(to: workDir.appendingPathComponent("escape.gguf"))
        let badBasenameURL = workDir.appendingPathComponent("..evil.gguf")
        try validBytes.write(to: badBasenameURL)

        let vm = SandruneMobileViewModel(
            models: SandruneModelItem.sampleCatalog,
            modelsDirectory: stagingDir
        )

        let traversalURL = URL(fileURLWithPath: "\(nestedDir.path)/../escape.gguf")
        let rejectedTraversal = await vm.importLocalModel(from: traversalURL)
        XCTAssertNil(rejectedTraversal)
        XCTAssertNotNil(vm.statusError)
        XCTAssertTrue(vm.statusError?.lowercased().contains("traversal") == true)
        XCTAssertEqual(vm.models, SandruneModelItem.sampleCatalog)

        let rejectedBadBase = await vm.importLocalModel(from: badBasenameURL)
        XCTAssertNil(rejectedBadBase)
        XCTAssertNotNil(vm.statusError)
        XCTAssertTrue(vm.statusError?.lowercased().contains("filename") == true)
        XCTAssertEqual(vm.models, SandruneModelItem.sampleCatalog)
    }
#endif

#if canImport(Sandrune)
    func testLiveBackendReportsMemoryAndDistinguishesMissingEngramFile() async throws {
        let engine = SandruneEngine()
        let available = await engine.availableMemoryBytes()
        XCTAssertGreaterThan(available, 0)

        let tmpDir = FileManager.default.temporaryDirectory
        let modelURL = tmpDir.appendingPathComponent("sandrune-test-model-\(UUID().uuidString).gguf")
        let missingEngramURL = tmpDir.appendingPathComponent("sandrune-missing-engram-\(UUID().uuidString).keng")
        try Data("stub".utf8).write(to: modelURL)
        defer { try? FileManager.default.removeItem(at: modelURL) }

        do {
            _ = try await engine.load(modelURL: modelURL, contextSize: 512, engramURL: missingEngramURL)
            XCTFail("Expected fileNotFound for missing engramURL")
        } catch let err as SandruneError {
            XCTAssertEqual(err, .fileNotFound(missingEngramURL))
        }
    }
#endif
}
