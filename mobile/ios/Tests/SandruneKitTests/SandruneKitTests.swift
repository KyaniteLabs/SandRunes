import Foundation
import XCTest
@testable import SandruneKit

private let gib: UInt64 = 1024 * 1024 * 1024
private let mib: UInt64 = 1024 * 1024

private final class MockSandruneBackend: ChatSessionBackend, @unchecked Sendable {
    private let lock = NSLock()
    var nextBudget: SandruneMemoryBudget
    var shouldRejectOOM = false
    var generatedOutput = "Sandrune Metal iOS response"
    var lfm = false
    var failGeneration = false
    var resetCount = 0
    var prompts: [String] = []
    var timing: SandruneReplyTiming?
    var initCount = 0
    var freeCount = 0
    var lastEngramPath: String?

    init(budget: SandruneMemoryBudget) { self.nextBudget = budget }
    func usesLFMChat(_ handle: OpaquePointer) -> Bool { lfm }
    func resetHistory(_ handle: OpaquePointer) { resetCount += 1 }
    func lastTiming(_ handle: OpaquePointer) -> SandruneReplyTiming? { timing }

    func queryMemoryBudget(modelPath: String?, contextSize: UInt32, safetyHeadroomBytes: UInt64, kvBytesPerToken: UInt64) throws -> SandruneMemoryBudget {
        lock.lock()
        defer { lock.unlock() }
        return nextBudget
    }

    func initializeContext(modelPath: String, engramPath: String?, contextSize: UInt32, safetyHeadroomBytes: UInt64, kvBytesPerToken: UInt64) throws -> (handle: OpaquePointer, budget: SandruneMemoryBudget) {
        lock.lock()
        defer { lock.unlock() }
        lastEngramPath = engramPath
        if shouldRejectOOM || !nextBudget.fitsInBudget {
            throw SandruneError.oomHeadroomExceeded(requiredBytes: nextBudget.estimatedTotalBytes, availableBytes: nextBudget.effectiveLimitBytes, safetyHeadroomBytes: nextBudget.safetyHeadroomBytes)
        }
        initCount += 1
        return (OpaquePointer(bitPattern: 0x1000 + initCount * 16)!, nextBudget)
    }

    func generateText(handle: OpaquePointer, prompt: String, maxTokens: Int32, temperature: Float, topP: Float) throws -> String {
        lock.lock()
        defer { lock.unlock() }
        prompts.append(prompt)
        if failGeneration { throw SandruneError.coolingDown }
        return lfm ? generatedOutput : "\(generatedOutput): \(prompt) (\(maxTokens))"
    }

    func freeContext(_ handle: OpaquePointer) {
        lock.lock()
        defer { lock.unlock() }
        freeCount += 1
    }
}

final class SandruneKitTests: XCTestCase {
    private func makeBudget(model: UInt64 = gib, ctx: UInt32 = 2048, phys: UInt64 = 6 * gib, jetsam: UInt64 = 3 * gib, metal: UInt64 = 3 * gib, queried: Bool = false) -> SandruneMemoryBudget {
        SandruneMemoryBudget.evaluate(
            modelBytes: model, contextSize: ctx, kvBytesPerToken: 128 * 1024,
            safetyHeadroomBytes: 512 * mib, physicalMemoryBytes: phys,
            jetsamAvailableBytes: jetsam, metalRecommendedMaxWorkingSetBytes: metal, jetsamQueried: queried
        )
    }

    func testDurationCountsIntervalsAndExcludesPrefill() {
        let cases: [(Int, Double, Double?)] = [(11, 0.5, 20), (1, 0.5, nil), (2, 0, nil), (2, .nan, nil), (0, 1, nil)]
        for (n, sec, expected) in cases {
            XCTAssertEqual(SandruneReplyTiming(generatedTokens: n, reusedTokens: 37, timeToFirstToken: 10, decodeDuration: sec).tokensPerSecond, expected)
        }
    }

    func testMeasuredZeroAvailableMemoryIsNotSimulatorFallback() {
        let budget = SandruneMemoryBudget.evaluate(
            modelBytes: 16, contextSize: 32, kvBytesPerToken: 1, safetyHeadroomBytes: 1,
            physicalMemoryBytes: 1024, jetsamAvailableBytes: 0, metalRecommendedMaxWorkingSetBytes: 512, jetsamQueried: true
        )
        XCTAssertEqual(budget.effectiveLimitBytes, 0)
        XCTAssertFalse(budget.fitsInBudget)
    }

    func testDictationReplacesInterimResultsWithoutDuplicatingDraft() {
        var draft = DictationDraft("Starting here")
        ["one", "one two", " "].forEach { draft.replace($0) }
        XCTAssertEqual(draft.text, "Starting here one two")
        XCTAssertEqual(draft.original, "Starting here")
        var multiline = DictationDraft("Keep this\n")
        multiline.replace("line")
        XCTAssertEqual(multiline.text, "Keep this\nline")
    }

    @MainActor
    func testSessionHistoryTimingAndManualRecovery() async throws {
        let mock = MockSandruneBackend(budget: makeBudget(model: 1024, phys: 8 * gib, jetsam: 4 * gib, metal: 4 * gib))
        mock.lfm = true
        mock.generatedOutput = "  Lyon\n"
        mock.timing = SandruneReplyTiming(generatedTokens: 3, reusedTokens: 0, timeToFirstToken: 1, decodeDuration: 0.1)
        let engine = SandruneEngine(backend: mock)
        try await engine.load(modelURL: FileManager.default.temporaryDirectory.appendingPathComponent("model.gguf"))
        let vm = SandruneMobileViewModel(engine: engine)
        vm.promptDraft = "Where?"
        await vm.sendPrompt()
        XCTAssertEqual(mock.resetCount, 1)
        XCTAssertEqual(vm.lastTokensPerSecond, 20)
        XCTAssertEqual(vm.messages.last?.tokensPerSecond, 20)
        vm.promptDraft = "Which country?"
        mock.failGeneration = true
        await vm.sendPrompt()
        XCTAssertEqual(vm.messages.count, 2)
        XCTAssertEqual(vm.promptDraft, "Which country?")
        XCTAssertFalse(vm.isGenerating)
        XCTAssertEqual(mock.prompts.last, mock.prompts[0] + "  Lyon\n<|im_end|>\n<|im_start|>user\nWhich country?<|im_end|>\n<|im_start|>assistant\n<think></think>")
        mock.failGeneration = false
        await vm.sendPrompt()
        XCTAssertEqual(mock.prompts[1], mock.prompts[2])
        XCTAssertEqual(mock.resetCount, 1)
        vm.clearConversation()
        XCTAssertNil(vm.lastReplyTiming)
        vm.promptDraft = "New topic"
        await vm.sendPrompt()
        XCTAssertEqual(mock.resetCount, 2)
        XCTAssertFalse(mock.prompts.last!.contains("Lyon"))
        mock.lfm = false
        mock.timing = nil
        vm.promptDraft = "  generic request  "
        await vm.sendPrompt()
        XCTAssertEqual(mock.prompts.last, "generic request")
        XCTAssertNil(vm.lastTokensPerSecond)
    }

    func testJetsamBudgetTable() {
        let fit = makeBudget(model: 2 * gib, metal: 4 * gib)
        XCTAssertEqual(fit.effectiveLimitBytes, 3 * gib)
        XCTAssertEqual(fit.estimatedKVCacheBytes, 256 * mib)
        XCTAssertEqual(fit.estimatedTotalBytes, 2 * gib + 768 * mib)
        XCTAssertTrue(fit.fitsInBudget)

        let over = makeBudget(model: 3 * gib, jetsam: 3 * gib + 256 * mib, metal: 4 * gib)
        XCTAssertFalse(over.fitsInBudget)
        XCTAssertGreaterThan(over.estimatedTotalBytes, over.effectiveLimitBytes)

        let metalFallback = makeBudget(model: gib, ctx: 1024, phys: 8 * gib, jetsam: 0, metal: 4 * gib)
        XCTAssertEqual(metalFallback.effectiveLimitBytes, 4 * gib)
        XCTAssertTrue(metalFallback.fitsInBudget)

        let physFallback = makeBudget(model: gib, ctx: 1024, phys: 10 * gib, jetsam: 0, metal: 0)
        XCTAssertEqual(physFallback.effectiveLimitBytes, 6 * gib)
        XCTAssertTrue(physFallback.fitsInBudget)

        let overflow = makeBudget(model: UInt64.max - 1024, ctx: 4096, phys: 8 * gib, jetsam: 4 * gib, metal: 4 * gib)
        XCTAssertEqual(overflow.estimatedTotalBytes, UInt64.max)
        XCTAssertFalse(overflow.fitsInBudget)
    }

    func testErrorContractsLocalizedDescriptions() {
        let cases: [SandruneError] = [
            .invalidArgument("bad arg"), .fileNotFound(URL(fileURLWithPath: "/tmp/missing.gguf")),
            .oomHeadroomExceeded(requiredBytes: 4096, availableBytes: 2048, safetyHeadroomBytes: 512),
            .modelLoadFailed(statusCode: -4, message: "load error"), .contextInitFailed(statusCode: -5, message: "ctx error"),
            .tokenizeFailed(statusCode: -6, message: "tok error"), .decodeFailed(statusCode: -7, message: "decode error"),
            .bufferTooSmall(requiredBytes: 8192), .modelNotLoaded, .backendUnavailable,
            .internalError(statusCode: -9, message: "internal")
        ]
        for err in cases { XCTAssertFalse(err.errorDescription?.isEmpty ?? true) }
    }

    func testEngineLifecycleLoadGenerateUnloadAndDeinit() async throws {
        let mock = MockSandruneBackend(budget: makeBudget())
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
        let loaded = try await engine!.load(modelURL: modelURL, contextSize: 2048, engramURL: URL(fileURLWithPath: "/tmp/test-engram.keng"))
        XCTAssertTrue(loaded.fitsInBudget)
        XCTAssertEqual(mock.lastEngramPath, "/tmp/test-engram.keng")
        let text = try await engine!.generate(prompt: "hi", maxTokens: 32)
        XCTAssertTrue(text.contains("hi"))
        await engine!.unload()
        let isLoadedAfter = await engine!.isLoaded
        XCTAssertFalse(isLoadedAfter)
        XCTAssertEqual(mock.freeCount, 1)
        _ = try await engine!.load(modelURL: modelURL, contextSize: 2048, engramURL: nil)
        XCTAssertEqual(mock.initCount, 2)
        engine = nil
        XCTAssertEqual(mock.freeCount, 2)
    }

    func testEngineLoadRejectsOOMHeadroom() async {
        let oomBudget = makeBudget(model: 4 * gib)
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
        let checks: [(KeyPath<SilicaHexPalette, String>, String, String)] = [
            (\.backgroundHex, "#0B0E12", "#F5F1E6"), (\.surfaceHex, "#11161D", "#FAF8F1"),
            (\.surfaceHiHex, "#18202A", "#E1DAC7"), (\.surfaceWellHex, "#070A0D", "#EAE4D4"),
            (\.textPrimaryHex, "#F4EFE2", "#12171D"), (\.textMutedHex, "#AAB6C2", "#3C4752"),
            (\.borderHairlineHex, "#212C38", "#CFC6B2"), (\.lineStrongHex, "#344659", "#9C927E"),
            (\.accentCopperHex, "#EADBB8", "#09586B"), (\.accentBrightHex, "#DFC896", "#08634B"),
            (\.sandGoldHex, "#DFC896", "#425900"), (\.euvCyanHex, "#4BC2D6", "#09586B"),
            (\.roofVerifiedHex, "#56D6B4", "#08634B"), (\.criticalRedHex, "#F26B7A", "#B4233C"),
            (\.onAccentHex, "#0B0E12", "#FAF8F1"), (\.textSecondaryHex, "#AAB6C2", "#3C4752"),
            (\.dieBackgroundHex, "#070A0D", "#FAF8F1"), (\.dieTextPrimaryHex, "#F4EFE2", "#12171D"),
            (\.dieTextSecondaryHex, "#AAB6C2", "#3C4752"), (\.dieTextMutedHex, "#AAB6C2", "#3C4752"),
            (\.diePanelTopHex, "#18202A", "#FAF8F1"), (\.diePanelBottomHex, "#070A0D", "#EAE4D4"),
            (\.dieDividerHex, "#212C38", "#CFC6B2"), (\.dieTrackFillHex, "#344659", "#9C927E"),
            (\.slcAmberHex, "#DFC896", "#425900"), (\.slcBadgeTextHex, "#DFC896", "#425900"),
            (\.duneCreamHex, "#EADBB8", "#EADBB8"), (\.duneOchreHex, "#CBE84E", "#425900"),
            (\.duneUmberHex, "#18202A", "#18202A"), (\.focusRingHex, "#F4EFE2", "#12171D")
        ]
        for (kp, darkVal, lightVal) in checks {
            XCTAssertEqual(SilicaHexPalette.dark[keyPath: kp], darkVal)
            XCTAssertEqual(SilicaHexPalette.light[keyPath: kp], lightVal)
        }
        let modes: [(Double?, Bool, Bool, Bool, Int, Int)] = [
            (nil, false, false, false, 2, 3), (98.9, false, false, false, 2, 3),
            (99, false, false, false, 3, 5), (99.9, false, false, false, 4, 5),
            (100, true, false, false, 3, 5), (nil, false, true, false, 4, 5),
            (100, false, true, true, 3, 7)
        ]
        for (roof, think, stream, listen, m, n) in modes {
            XCTAssertEqual(ChladniMode.live(roofPct: roof, thinkingActive: think, streamingActive: stream, voiceListening: listen), ChladniMode(m: m, n: n))
        }
        let amp = ChladniFieldMath.amplitude(nx: 0.25, ny: -0.4, mode: ChladniMode(m: 3, n: 5), phase: ChladniFieldMath.staticPhase)
        XCTAssertTrue((0.0...2.0).contains(amp))
    }

    func testSiliconRoofMetricsVernierAndSLCHonesty() {
        let dram = SiliconRoofMetrics(deviceName: "Apple Silicon", kernelName: "f16", roofPercent: 99.7, bandwidthGBs: 84.6, dramReferenceGBs: 84.9, tokensPerSecond: 42.5)
        XCTAssertEqual(dram.verdict, .floorCleared)
        XCTAssertEqual(dram.memoryPathBadge, "DRAM")
        XCTAssertEqual(dram.vernierFraction, 0.85, accuracy: 1e-6)
        XCTAssertEqual(dram.marginAboveFloor ?? 0, 0.7, accuracy: 1e-6)
        XCTAssertEqual(dram.marginToGoal ?? 0, 0.2, accuracy: 1e-6)

        let goal = SiliconRoofMetrics(deviceName: "Apple Silicon", kernelName: "f16", roofPercent: 99.9, bandwidthGBs: 84.8)
        XCTAssertEqual(goal.verdict, .goalReached)
        XCTAssertEqual(goal.vernierFraction, 0.95, accuracy: 1e-6)

        let slc = SiliconRoofMetrics(deviceName: "Apple M4", kernelName: "q4_0", roofPercent: nil, bandwidthGBs: 110.3, dramReferenceGBs: 106.5, isSLCCacheAssisted: true)
        XCTAssertEqual(slc.verdict, .cacheAssisted)
        XCTAssertEqual(slc.memoryPathBadge, "*SLC")
        XCTAssertEqual(slc.vernierFraction, 0.0, accuracy: 1e-6)
    }

    func testSharedMeshSSRFVectorsLive() throws {
        var repoRoot = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { repoRoot.deleteLastPathComponent() }
        let root = try JSONSerialization.jsonObject(with: Data(contentsOf: repoRoot.appendingPathComponent("tests/mesh_ssrf_vectors.json"))) as? [String: Any]
        guard let root = root else {
            XCTFail("Expected JSON object")
            return
        }
        for e in (root["allowed_hosts"] as? [[String: Any]] ?? []) {
            let input = e["input"] as? String ?? ""
            let res = try SandruneMeshValidator.classifyHost(input)
            XCTAssertEqual(res.host, e["canonical"] as? String ?? "", input)
            XCTAssertEqual(res.transport.rawValue, e["transport"] as? String ?? "", input)
        }
        for bad in (root["rejected_hosts"] as? [String] ?? []) {
            XCTAssertThrowsError(try SandruneMeshValidator.classifyHost(bad), bad)
        }
        for e in (root["peer_ids"] as? [[String: Any]] ?? []) {
            XCTAssertEqual(SandruneMeshValidator.peerID(host: e["host"] as? String ?? "", port: e["port"] as? Int ?? 0), e["expected"] as? String ?? "")
        }
        for e in (root["http_framing_rejected"] as? [[String: Any]] ?? []) {
            XCTAssertThrowsError(try SandruneMeshValidator.validateHTTPRequestFraming(
                method: e["method"] as? String ?? "", path: e["path"] as? String ?? "",
                hostHeader: e["host_header"] as? String ?? "", headers: e["headers"] as? [String: String] ?? [:]
            ))
        }
    }

#if canImport(SwiftUI)
    private func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @MainActor
    func testViewModelClearsLoadedModelIDWhenReplacementLoadFails() async {
        let mock = MockSandruneBackend(budget: makeBudget())
        let engine = SandruneEngine(backend: mock)
        let modelA = SandruneModelItem(id: "model-a", name: "ModelA", parameterScale: "4B", quantFormat: "Q4_K", sizeGiB: 2.0, fileURL: URL(fileURLWithPath: "/tmp/model-a.gguf"))
        let modelB = SandruneModelItem(id: "model-b", name: "ModelB", parameterScale: "7B", quantFormat: "Q4_K", sizeGiB: 4.0, fileURL: URL(fileURLWithPath: "/tmp/model-b.gguf"))
        let vm = SandruneMobileViewModel(engine: engine, models: [modelA, modelB])
        await vm.loadModel(modelA)
        XCTAssertEqual(vm.loadedModelID, "model-a")
        mock.shouldRejectOOM = true
        await vm.loadModel(modelB)
        XCTAssertNil(vm.loadedModelID)
        XCTAssertNotNil(vm.statusError)
        XCTAssertFalse(vm.isLoadingModel)
        let loadedAfter = await engine.isLoaded
        XCTAssertFalse(loadedAfter)
    }

    @MainActor
    func testUnboundKengNeverAutoLoadsButExplicitOperatorSelectionDoes() async throws {
        let directory = try makeTempDir("sandrune-keng-binding")
        defer { try? FileManager.default.removeItem(at: directory) }
        let modelURL = directory.appendingPathComponent("model.gguf")
        let sibling = directory.appendingPathComponent("model.keng")
        try Data([0x47, 0x47, 0x55, 0x46, 0x01]).write(to: modelURL)
        try Data([0x4b, 0x45, 0x4e, 0x47, 0x01]).write(to: sibling)
        let imported = SandruneModelItem.importedItem(from: modelURL, sanitizedFilename: "model.gguf")
        XCTAssertNil(imported.engramURL)
        let legacyHint = SandruneModelItem(id: "legacy", name: "Model", parameterScale: "4B", quantFormat: "Q4_K", sizeGiB: 1, fileURL: modelURL, engramURL: sibling)
        let mock = MockSandruneBackend(budget: makeBudget())
        let engine = SandruneEngine(backend: mock)
        let vm = SandruneMobileViewModel(engine: engine, models: [legacyHint], modelsDirectory: directory)
        await vm.loadModel(legacyHint)
        XCTAssertEqual(vm.loadedModelID, legacyHint.id)
        XCTAssertNil(mock.lastEngramPath)
        await vm.unloadModel()
        await vm.loadModel(legacyHint, engramURL: sibling)
        XCTAssertEqual(vm.loadedModelID, legacyHint.id)
        let staged = try XCTUnwrap(mock.lastEngramPath)
        XCTAssertNotEqual(staged, sibling.path)
        XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: staged)), try Data(contentsOf: sibling))
        await vm.unloadModel()
        XCTAssertFalse(FileManager.default.fileExists(atPath: staged))
    }

    @MainActor
    func testExplicitKengRejectsSamePathSameLengthModelReplacement() async throws {
        let dir = try makeTempDir("sandrune-keng-replace")
        defer { try? FileManager.default.removeItem(at: dir) }
        let model = dir.appendingPathComponent("model.gguf"), side = dir.appendingPathComponent("model.keng")
        let original = Data([0x47,0x47,0x55,0x46,1]), replaced = Data([0x47,0x47,0x55,0x46,2])
        try original.write(to: model); try Data([0x4b,0x45,0x4e,0x47,1]).write(to: side)
        let item = SandruneModelItem.importedItem(from: model, sanitizedFilename: "model.gguf")
        let identity = try SandruneFileIdentity.capture(model)
        try replaced.write(to: model, options: .atomic)
        let mock = MockSandruneBackend(budget: makeBudget())
        let vm = SandruneMobileViewModel(engine: SandruneEngine(backend: mock), models: [item], modelsDirectory: dir)
        await vm.loadExplicitModel(item, expected: identity, sidecar: side)
        XCTAssertNil(vm.loadedModelID); XCTAssertEqual(mock.initCount, 0); XCTAssertNotNil(vm.statusError)
    }

    func testKengSnapshotNeverCopiesSubstitutedPathAfterOpen() throws {
        let dir = try makeTempDir("sandrune-keng-descriptor")
        defer { try? FileManager.default.removeItem(at: dir) }
        let side = dir.appendingPathComponent("model.keng"), dest = dir.appendingPathComponent("private.keng")
        let original = Data([0x4b,0x45,0x4e,0x47,1]), replacement = Data([0x4b,0x45,0x4e,0x47,2])
        try original.write(to: side)
        let (handle, identity) = try SandruneFileIdentity.openChecked(side)
        defer { try? handle.close() }
        try replacement.write(to: side, options: .atomic)
        do {
            try SandruneExplicitFiles.copyChecked(handle, identity: identity, magic: Data([0x4b,0x45,0x4e,0x47]), to: dest)
            XCTAssertEqual(try Data(contentsOf: dest), original)
        } catch { XCTAssertFalse(FileManager.default.fileExists(atPath: dest.path)) }
    }

    func testExplicitLeaseScavengingOnlyOwnedUnlockedAndSplitDenied() throws {
        let dir = try makeTempDir("sandrune-lease")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fm = FileManager.default
        let live = try SandruneExplicitLease.create(in: dir)
        defer { live.remove() }
        let unmarked = dir.appendingPathComponent("sandrune-explicit-\(UUID().uuidString)")
        try fm.createDirectory(at: unmarked, withIntermediateDirectories: false)
        let orphan = dir.appendingPathComponent("sandrune-explicit-\(UUID().uuidString)")
        try fm.createDirectory(at: orphan, withIntermediateDirectories: false)
        try Data("sandrune-explicit-v1\n".utf8).write(to: orphan.appendingPathComponent("owner"))
        try Data().write(to: orphan.appendingPathComponent("lease"))
        try Data([1]).write(to: orphan.appendingPathComponent("selected.gguf"))
        SandruneExplicitLease.scavenge(in: dir)
        XCTAssertTrue(fm.fileExists(atPath: live.directory.path)); XCTAssertTrue(fm.fileExists(atPath: unmarked.path)); XCTAssertFalse(fm.fileExists(atPath: orphan.path))
        let split = dir.appendingPathComponent("model-00001-of-00002.gguf"), side = dir.appendingPathComponent("model.keng")
        try Data([0x47,0x47,0x55,0x46,1]).write(to: split); try Data([0x4b,0x45,0x4e,0x47,1]).write(to: side)
        XCTAssertThrowsError(try SandruneExplicitFiles.stage(model: split, expected: .capture(split), sidecar: side))
    }

    @MainActor
    func testRetainedEngineOwnsSnapshotAfterViewModelDeinit() async throws {
        let dir = try makeTempDir("sandrune-engine-ownership")
        defer { try? FileManager.default.removeItem(at: dir) }
        let model = dir.appendingPathComponent("model.gguf"), side = dir.appendingPathComponent("model.keng")
        try Data([0x47,0x47,0x55,0x46,1]).write(to: model); try Data([0x4b,0x45,0x4e,0x47,1]).write(to: side)
        let item = SandruneModelItem.importedItem(from: model, sanitizedFilename: "model.gguf")
        let mock = MockSandruneBackend(budget: makeBudget()), engine = SandruneEngine(backend: mock)
        var vm: SandruneMobileViewModel? = SandruneMobileViewModel(engine: engine, models: [item], modelsDirectory: dir)
        weak var weakVM = vm
        await vm?.loadModel(item, engramURL: side)
        let staged = try XCTUnwrap(mock.lastEngramPath)
        XCTAssertTrue(FileManager.default.fileExists(atPath: staged))
        vm = nil
        XCTAssertNil(weakVM)
        SandruneExplicitLease.scavenge(in: FileManager.default.temporaryDirectory)
        XCTAssertTrue(FileManager.default.fileExists(atPath: staged))
        let loaded = await engine.isLoaded
        XCTAssertTrue(loaded); XCTAssertEqual(mock.freeCount, 0)
        await engine.unload()
        XCTAssertEqual(mock.freeCount, 1); XCTAssertFalse(FileManager.default.fileExists(atPath: staged))
    }

    @MainActor
    func testImportLocalModelAcceptsValidGGUFMagicAndPopulatesCatalog() async throws {
        let fm = FileManager.default
        let workDir = try makeTempDir("sandrune-import")
        let stagingDir = workDir.appendingPathComponent("staged", isDirectory: true)
        defer { try? fm.removeItem(at: workDir) }

        let ggufBytes = Data([0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04])
        let srcURL = workDir.appendingPathComponent("Qwen3-4B-Q4_K.GGUF")
        try ggufBytes.write(to: srcURL)
        let symURL = workDir.appendingPathComponent("Qwen3-4B-Sym.gguf")
        try fm.createSymbolicLink(at: symURL, withDestinationURL: srcURL)

        let vm = SandruneMobileViewModel(models: SandruneModelItem.sampleCatalog, modelsDirectory: stagingDir)
        let imported = await vm.importLocalModel(from: symURL)
        XCTAssertNotNil(imported?.fileURL)
        if let stagedURL = imported?.fileURL {
            XCTAssertEqual(stagedURL.lastPathComponent, "Qwen3-4B-Sym.gguf")
            let vals = try stagedURL.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            XCTAssertEqual(vals.isRegularFile, true)
            XCTAssertNotEqual(vals.isSymbolicLink, true)
            XCTAssertTrue(SandruneModelItem.validateGGUFMagic(try SandruneModelItem.readGGUFMagicHeader(from: stagedURL)))
        }
        vm.loadedModelID = imported?.id
        if await vm.importLocalModel(from: symURL) != nil { XCTFail("Expected nil while model loaded") }
        XCTAssertTrue(vm.statusError?.lowercased().contains("unload") == true)

        let restartedVM = SandruneMobileViewModel(models: SandruneModelItem.sampleCatalog, modelsDirectory: stagingDir)
        await restartedVM.loadPersistedModels()
        XCTAssertTrue(restartedVM.models.contains { $0.id == imported?.id && $0.fileURL != nil })
    }

    @MainActor
    func testImportLocalModelRejectsInvalidGGUFMagicBytes() async throws {
        let workDir = try makeTempDir("sandrune-bad-magic")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let badVM = SandruneMobileViewModel(models: SandruneModelItem.sampleCatalog, modelsDirectory: workDir.appendingPathComponent("staged"))
        let url = workDir.appendingPathComponent("fake-model.gguf")
        try Data("NOT_GGUF_PAYLOAD".utf8).write(to: url)
        if await badVM.importLocalModel(from: url) != nil { XCTFail("Expected nil for invalid GGUF magic") }
        XCTAssertTrue(badVM.statusError?.lowercased().contains("magic") == true)
    }

    @MainActor
    func testImportLocalModelRejectsPathTraversalAndBadFilenames() async throws {
        let workDir = try makeTempDir("sandrune-traversal")
        let nestedDir = workDir.appendingPathComponent("nested", isDirectory: true)
        try FileManager.default.createDirectory(at: nestedDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workDir) }
        let ggufBytes = Data([0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00])
        let badVM = SandruneMobileViewModel(models: SandruneModelItem.sampleCatalog, modelsDirectory: workDir.appendingPathComponent("staged"))
        for (name, expect) in [("weights.bin", ".gguf"), ("..evil.gguf", "filename")] {
            let url = workDir.appendingPathComponent(name)
            try ggufBytes.write(to: url)
            if await badVM.importLocalModel(from: url) != nil { XCTFail("Expected nil for \(name)") }
            XCTAssertTrue(badVM.statusError?.lowercased().contains(expect) == true, name)
        }
        try ggufBytes.write(to: workDir.appendingPathComponent("escape.gguf"))
        if await badVM.importLocalModel(from: URL(fileURLWithPath: "\(nestedDir.path)/../escape.gguf")) != nil { XCTFail("Expected nil for traversal path") }
        XCTAssertTrue(badVM.statusError?.lowercased().contains("traversal") == true)
        for bad in ["../escape.gguf", "..hidden.gguf", "sub/model.gguf", "sub\\model.gguf", "bad\u{0001}model.gguf", ".gguf", "   ", "model.bin"] {
            XCTAssertThrowsError(try SandruneModelItem.sanitizeImportedFilename(bad))
        }
    }

    @MainActor
    func testMeshValidatorSSEAndZeroLocalModelPeerSelection() throws {
        XCTAssertEqual(try SandruneMeshValidator.parseEndpoint("100.64.1.9:8081").transport, .tailnet)
        XCTAssertEqual(try SandruneMeshValidator.parseEndpoint("http://m4-air.tail1234.ts.net:8080").transport, .tailnet)
        XCTAssertEqual(try SandruneMeshValidator.parseEndpoint("192.168.1.42:8080").transport, .lan)
        for bad in ["169.254.169.254:80", "8.8.8.8:8080", "https://evil.example:443", "http://user:pass@100.64.1.9:8080"] {
            XCTAssertThrowsError(try SandruneMeshValidator.parseEndpoint(bad), bad)
        }
        for badHost in ["fd:1::1", "fe80::1", "fe80::1%eth0", "studio.local%2f", "::ffff:169.254.169.254"] {
            XCTAssertThrowsError(try SandruneMeshValidator.classifyHost(badHost), badHost)
        }
        XCTAssertEqual(try SandruneMeshValidator.classifyHost("fd7a:115c:a1e0::42").transport, .tailnet)
        XCTAssertEqual(try SandruneMeshValidator.classifyHost("fd12:3456:789a::1").transport, .lan)
        XCTAssertEqual(SandruneMeshValidator.peerID(host: "127.0.0.1", port: 8080), "peer-b678fa77dde4")
        XCTAssertEqual(SandruneMeshValidator.peerID(host: "192.168.1.42", port: 8080), "peer-3f52eec8f577")
        XCTAssertThrowsError(try SandruneMeshValidator.validateHTTPRequestFraming(method: "GET\r\nEvil: 1", path: "/health", hostHeader: "studio.local:8080", headers: [:]))
        XCTAssertThrowsError(try SandruneMeshValidator.validateHTTPRequestFraming(method: "GET", path: "/health", hostHeader: "studio.local:8080", headers: ["Authorization": "Bearer a\r\nX-Inj: 1"]))
        XCTAssertEqual(try SandruneMeshValidator.resolveAndPinEndpoint(scheme: "http", host: "localhost", port: 8080).pinnedIP, "127.0.0.1")

        let d1 = SandruneSSEDelta.parse(line: #"data: {"choices":[{"delta":{"content":"Hi","reasoning_content":"ok"},"finish_reason":"length"}],"usage":{"completion_tokens":2},"timings":{"predicted_n":282,"predicted_ms":11000.0,"cache_n":6}}"#)
        XCTAssertEqual(d1, SandruneSSEDelta(content: "Hi", reasoningContent: "ok", completionTokens: 2, isDone: false, predictedTokens: 282, predictedMs: 11000.0, cacheTokens: 6, finishReason: "length"))
        XCTAssertEqual(SandruneSSEDelta.parse(line: "data: [DONE]")?.isDone, true)

        let capped = SandruneRemoteChatClient.composeAssistantContent(reasoning: "step 1", content: "", hitLengthLimit: true)
        XCTAssertTrue(capped.contains("<think>") && capped.contains("Reached max token limit"))
        let combined = SandruneRemoteChatClient.composeAssistantContent(reasoning: "hidden trace", content: "Pong!", hitLengthLimit: false)
        XCTAssertEqual(SandruneRemoteChatClient.stripThinkingBlocks(combined), "Pong!")
        let turn2 = SandruneRemoteChatClient.buildChatPayload(model: "cascade-3-30b-a3b", draft: "Explain more", history: [SandruneChatMessage(role: .user, content: "ping"), SandruneChatMessage(role: .assistant, content: combined)], maxTokens: 2048)
        XCTAssertNil(turn2["temperature"])
        XCTAssertNil(turn2["top_p"])
        let sent = turn2["messages"] as? [[String: String]]
        XCTAssertEqual(sent?[1]["content"], "Pong!")
        XCTAssertEqual(sent?[1]["reasoning_content"], "hidden trace")
        let capWs = SandruneRemoteChatClient.composeAssistantContent(reasoning: "  indented thought\n", content: "", hitLengthLimit: true)
        let capPayload = SandruneRemoteChatClient.buildChatPayload(model: "cascade-3-30b-a3b", draft: "retry", history: [SandruneChatMessage(role: .assistant, content: capWs)], maxTokens: 512)["messages"] as? [[String: String]]
        XCTAssertEqual(capPayload?[0]["content"], "")
        XCTAssertEqual(capPayload?[0]["reasoning_content"], "  indented thought\n")
        let custom = SandruneRemoteChatClient.buildChatPayload(model: "cascade-3-30b-a3b", draft: "Explain more", history: [], maxTokens: 2048, temperature: 0.3, topP: 0.85)
        XCTAssertEqual(custom["temperature"] as? Double ?? -1, 0.3, accuracy: 1e-4)
        XCTAssertEqual(custom["top_p"] as? Double ?? -1, 0.85, accuracy: 1e-4)

        let vm = SandruneMobileViewModel(models: [])
        XCTAssertGreaterThanOrEqual(vm.maxTokens, 1024)
        XCTAssertFalse(vm.hasActiveInferenceTarget)
        let peer = SandruneMeshPeer(name: "M4 Air", host: "100.64.1.9", port: 8081, transport: .tailnet, gpu: "Apple M4", models: ["qwen4-35b-a3b"], isOnline: true)
        vm.upsertDiscoveredPeer(peer)
        vm.selectMeshPeer(peer.id)
        XCTAssertTrue(vm.hasActiveInferenceTarget && vm.activeTargetLabel.contains("M4 Air") && vm.activeTargetLabel.contains("qwen4-35b-a3b"))
        vm.removeMeshPeer(id: peer.id)
        XCTAssertFalse(vm.hasActiveInferenceTarget)
    }

    @MainActor
    func testMeshSurfacesTopologyAndModelProbeFailures() async throws {
        if case .success = await SandruneMeshValidator.fetchTopologyResult(host: "100.64.1.9", port: 0) { XCTFail("Expected invalid port failure") }
        if case .success = await SandruneMeshValidator.fetchTopologyResult(host: "8.8.8.8", port: 8080) { XCTFail("Expected public host failure") }
        XCTAssertThrowsError(try SandruneMeshValidator.parseTopologyPeersJSON(Data("{bad".utf8)))
        XCTAssertThrowsError(try SandruneMeshValidator.parseTopologyPeersJSON(Data("{}".utf8)))
        let topo = try SandruneMeshValidator.parseTopologyPeersJSON(Data(#"{"nodes":[{"name":"node-a","ip":"100.64.1.9","port":8081,"online":true,"models":["demo-q4"]}]}"#.utf8))
        XCTAssertEqual(topo.first?.activeModel, "demo-q4")
        XCTAssertThrowsError(try SandruneRemoteChatClient.parseModelsJSON(Data("not-json".utf8)))
        XCTAssertThrowsError(try SandruneRemoteChatClient.parseModelsJSON(Data("{\"ok\":true}".utf8)))
        XCTAssertEqual(try SandruneRemoteChatClient.parseModelsJSON(Data(#"{"data":[{"id":"model-a"},{"id":"model-b"}]}"#.utf8)), ["model-a", "model-b"])

        var peer = SandruneMeshPeer(name: "Pinned Node", host: "100.64.1.10", port: 8443, scheme: "https", transport: .tailnet, isOnline: true, modelProbeError: "Model list parse failed")
        XCTAssertTrue(peer.displaySubtitle.contains("Model list parse failed"))
        XCTAssertEqual(try JSONDecoder().decode(SandruneMeshPeer.self, from: JSONEncoder().encode(peer)).modelProbeError, "Model list parse failed")
        let vm = SandruneMobileViewModel(models: [])
        vm.upsertDiscoveredPeer(peer)
        XCTAssertEqual(vm.meshPeers.first?.modelProbeError, "Model list parse failed")
        peer.models = ["model-a"]
        peer.activeModel = "model-a"
        peer.modelProbeError = nil
        vm.upsertDiscoveredPeer(peer)
        XCTAssertNil(vm.meshPeers.first?.modelProbeError)
    }
#endif

#if canImport(Sandrune)
    func testLiveBackendReportsMemoryAndDistinguishesMissingEngramFile() async throws {
        let engine = SandruneEngine()
        let available = await engine.availableMemoryBytes()
        XCTAssertGreaterThan(available, 0)
        let modelURL = FileManager.default.temporaryDirectory.appendingPathComponent("sandrune-test-model-\(UUID().uuidString).gguf")
        let missingEngramURL = FileManager.default.temporaryDirectory.appendingPathComponent("sandrune-missing-engram-\(UUID().uuidString).keng")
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
