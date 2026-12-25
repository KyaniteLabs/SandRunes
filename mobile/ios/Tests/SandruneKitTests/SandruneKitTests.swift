import Foundation
import XCTest
@testable import SandruneKit

private final class MockSandruneBackend: ChatSessionBackend, @unchecked Sendable {
    private let lock = NSLock()
    var nextBudget: SandruneMemoryBudget
    var shouldRejectOOM: Bool = false
    var generatedOutput: String = "Sandrune Metal iOS response"
    var lfm = false
    var failGeneration = false
    var resetCount = 0
    var prompts: [String] = []
    var timing: SandruneReplyTiming?

    func usesLFMChat(_ handle: OpaquePointer) -> Bool { lfm }
    func resetHistory(_ handle: OpaquePointer) { resetCount += 1 }
    func lastTiming(_ handle: OpaquePointer) -> SandruneReplyTiming? { timing }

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
        prompts.append(prompt)
        if failGeneration { throw SandruneError.coolingDown }
        if lfm { return generatedOutput }
        return "\(generatedOutput): \(prompt) (\(maxTokens))"
    }

    func freeContext(_ handle: OpaquePointer) {
        lock.lock()
        defer { lock.unlock() }
        freeCount += 1
    }
}

final class SandruneKitTests: XCTestCase {
    func testDurationCountsIntervalsAndExcludesPrefill() {
        func rate(_ n: Int, _ seconds: Double) -> Double? {
            SandruneReplyTiming(generatedTokens: n, reusedTokens: 37,
                                timeToFirstToken: 10, decodeDuration: seconds).tokensPerSecond
        }
        XCTAssertEqual(rate(11, 0.5), 20)
        XCTAssertNil(rate(1, 0.5))
        XCTAssertNil(rate(2, 0))
        XCTAssertNil(rate(2, .nan))
        XCTAssertNil(rate(0, 1))
    }

    func testMeasuredZeroAvailableMemoryIsNotSimulatorFallback() {
        let budget = SandruneMemoryBudget.evaluate(
            modelBytes: 16, contextSize: 32, kvBytesPerToken: 1, safetyHeadroomBytes: 1,
            physicalMemoryBytes: 1024, jetsamAvailableBytes: 0,
            metalRecommendedMaxWorkingSetBytes: 512, jetsamQueried: true
        )
        XCTAssertEqual(budget.effectiveLimitBytes, 0)
        XCTAssertFalse(budget.fitsInBudget)
    }

    func testDictationReplacesInterimResultsWithoutDuplicatingDraft() {
        var draft = DictationDraft("Starting here")
        draft.replace("one")
        draft.replace("one two")
        draft.replace(" ")
        XCTAssertEqual(draft.text, "Starting here one two")
        XCTAssertEqual(draft.original, "Starting here")
        var multiline = DictationDraft("Keep this\n")
        multiline.replace("line")
        XCTAssertEqual(multiline.text, "Keep this\nline")
    }

    @MainActor
    func testSessionHistoryTimingAndManualRecovery() async throws {
        let mock = MockSandruneBackend(budget: .evaluate(
            modelBytes: 1024, physicalMemoryBytes: 8 << 30,
            jetsamAvailableBytes: 4 << 30, metalRecommendedMaxWorkingSetBytes: 4 << 30
        ))
        mock.lfm = true
        mock.generatedOutput = "  Lyon\n"
        mock.timing = SandruneReplyTiming(generatedTokens: 3, reusedTokens: 0,
                                         timeToFirstToken: 1, decodeDuration: 0.1)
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
        XCTAssertEqual(mock.prompts.count, 2)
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
        let dark = SilicaHexPalette.dark
        XCTAssertEqual(dark.backgroundHex, "#0B0E12")
        XCTAssertEqual(dark.surfaceHex, "#11161D")
        XCTAssertEqual(dark.surfaceHiHex, "#18202A")
        XCTAssertEqual(dark.surfaceWellHex, "#070A0D")
        XCTAssertEqual(dark.textPrimaryHex, "#F4EFE2")
        XCTAssertEqual(dark.textMutedHex, "#AAB6C2")
        XCTAssertEqual(dark.borderHairlineHex, "#212C38")
        XCTAssertEqual(dark.lineStrongHex, "#344659")
        XCTAssertEqual(dark.accentCopperHex, "#EADBB8")
        XCTAssertEqual(dark.accentBrightHex, "#DFC896")
        XCTAssertEqual(dark.sandGoldHex, "#DFC896")
        XCTAssertEqual(dark.euvCyanHex, "#4BC2D6")
        XCTAssertEqual(dark.roofVerifiedHex, "#56D6B4")
        XCTAssertEqual(dark.criticalRedHex, "#F26B7A")
        XCTAssertEqual(dark.onAccentHex, "#0B0E12")
        XCTAssertEqual(dark.textSecondaryHex, "#AAB6C2")
        XCTAssertEqual(dark.dieBackgroundHex, "#070A0D")
        XCTAssertEqual(dark.dieTextPrimaryHex, "#F4EFE2")
        XCTAssertEqual(dark.dieTextSecondaryHex, "#AAB6C2")
        XCTAssertEqual(dark.dieTextMutedHex, "#AAB6C2")
        XCTAssertEqual(dark.diePanelTopHex, "#18202A")
        XCTAssertEqual(dark.diePanelBottomHex, "#070A0D")
        XCTAssertEqual(dark.dieDividerHex, "#212C38")
        XCTAssertEqual(dark.dieTrackFillHex, "#344659")
        XCTAssertEqual(dark.slcAmberHex, "#DFC896")
        XCTAssertEqual(dark.slcBadgeTextHex, "#DFC896")
        XCTAssertEqual(dark.duneCreamHex, "#EADBB8")
        XCTAssertEqual(dark.duneOchreHex, "#CBE84E")
        XCTAssertEqual(dark.duneUmberHex, "#18202A")
        XCTAssertEqual(dark.focusRingHex, "#F4EFE2")

        let light = SilicaHexPalette.light
        XCTAssertEqual(light.backgroundHex, "#F5F1E6")
        XCTAssertEqual(light.surfaceHex, "#FAF8F1")
        XCTAssertEqual(light.surfaceHiHex, "#E1DAC7")
        XCTAssertEqual(light.surfaceWellHex, "#EAE4D4")
        XCTAssertEqual(light.textPrimaryHex, "#12171D")
        XCTAssertEqual(light.textMutedHex, "#3C4752")
        XCTAssertEqual(light.borderHairlineHex, "#CFC6B2")
        XCTAssertEqual(light.lineStrongHex, "#9C927E")
        XCTAssertEqual(light.accentCopperHex, "#09586B")
        XCTAssertEqual(light.accentBrightHex, "#08634B")
        XCTAssertEqual(light.sandGoldHex, "#425900")
        XCTAssertEqual(light.euvCyanHex, "#09586B")
        XCTAssertEqual(light.roofVerifiedHex, "#08634B")
        XCTAssertEqual(light.criticalRedHex, "#B4233C")
        XCTAssertEqual(light.onAccentHex, "#FAF8F1")
        XCTAssertEqual(light.textSecondaryHex, "#3C4752")
        XCTAssertEqual(light.dieBackgroundHex, "#FAF8F1")
        XCTAssertEqual(light.dieTextPrimaryHex, "#12171D")
        XCTAssertEqual(light.dieTextSecondaryHex, "#3C4752")
        XCTAssertEqual(light.dieTextMutedHex, "#3C4752")
        XCTAssertEqual(light.diePanelTopHex, "#FAF8F1")
        XCTAssertEqual(light.diePanelBottomHex, "#EAE4D4")
        XCTAssertEqual(light.dieDividerHex, "#CFC6B2")
        XCTAssertEqual(light.dieTrackFillHex, "#9C927E")
        XCTAssertEqual(light.slcAmberHex, "#425900")
        XCTAssertEqual(light.slcBadgeTextHex, "#425900")
        XCTAssertEqual(light.duneCreamHex, "#EADBB8")
        XCTAssertEqual(light.duneOchreHex, "#425900")
        XCTAssertEqual(light.duneUmberHex, "#18202A")
        XCTAssertEqual(light.focusRingHex, "#12171D")

        func mode(_ roof: Double?, thinking: Bool = false, streaming: Bool = false,
                  listening: Bool = false) -> ChladniMode {
            ChladniMode.live(roofPct: roof, thinkingActive: thinking,
                             streamingActive: streaming, voiceListening: listening)
        }
        XCTAssertEqual(mode(nil), ChladniMode(m: 2, n: 3))
        XCTAssertEqual(mode(98.9), ChladniMode(m: 2, n: 3))
        XCTAssertEqual(mode(99), ChladniMode(m: 3, n: 5))
        XCTAssertEqual(mode(99.9), ChladniMode(m: 4, n: 5))
        XCTAssertEqual(mode(100, thinking: true), ChladniMode(m: 3, n: 5))
        XCTAssertEqual(mode(nil, streaming: true), ChladniMode(m: 4, n: 5))
        XCTAssertEqual(mode(100, streaming: true, listening: true), ChladniMode(m: 3, n: 7))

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

    func testSharedMeshSSRFVectorsLive() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // SandruneKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // ios
            .deletingLastPathComponent() // mobile
            .deletingLastPathComponent() // repo root
        let vecURL = repoRoot.appendingPathComponent("tests/mesh_ssrf_vectors.json")
        let vecData = try Data(contentsOf: vecURL)
        guard let root = try JSONSerialization.jsonObject(with: vecData) as? [String: Any] else {
            XCTFail("tests/mesh_ssrf_vectors.json must be a JSON object")
            return
        }

        let allowed = root["allowed_hosts"] as? [[String: Any]] ?? []
        XCTAssertFalse(allowed.isEmpty, "allowed_hosts must be non-empty")
        for entry in allowed {
            let input = entry["input"] as? String ?? ""
            let expectedCanon = entry["canonical"] as? String ?? ""
            let expectedTransport = entry["transport"] as? String ?? ""
            let res = try SandruneMeshValidator.classifyHost(input)
            XCTAssertEqual(res.host, expectedCanon, "canonical host mismatch for \(input)")
            let actualTransport: String
            switch res.transport {
            case .loopback: actualTransport = "loopback"
            case .lan: actualTransport = "lan"
            case .tailnet: actualTransport = "tailnet"
            }
            XCTAssertEqual(actualTransport, expectedTransport, "transport mismatch for \(input)")
        }

        let rejected = root["rejected_hosts"] as? [String] ?? []
        XCTAssertFalse(rejected.isEmpty, "rejected_hosts must be non-empty")
        for bad in rejected {
            XCTAssertThrowsError(try SandruneMeshValidator.classifyHost(bad), "expected reject for \(bad)")
        }

        let peerIDs = root["peer_ids"] as? [[String: Any]] ?? []
        XCTAssertFalse(peerIDs.isEmpty, "peer_ids must be non-empty")
        for entry in peerIDs {
            let host = entry["host"] as? String ?? ""
            let port = entry["port"] as? Int ?? 0
            let expected = entry["expected"] as? String ?? ""
            XCTAssertEqual(SandruneMeshValidator.peerID(host: host, port: port), expected, "peerID mismatch for \(host):\(port)")
        }

        let framingRejected = root["http_framing_rejected"] as? [[String: Any]] ?? []
        XCTAssertFalse(framingRejected.isEmpty, "http_framing_rejected must be non-empty")
        for entry in framingRejected {
            let method = entry["method"] as? String ?? ""
            let path = entry["path"] as? String ?? ""
            let hostHeader = entry["host_header"] as? String ?? ""
            let headers = entry["headers"] as? [String: String] ?? [:]
            XCTAssertThrowsError(
                try SandruneMeshValidator.validateHTTPRequestFraming(
                    method: method,
                    path: path,
                    hostHeader: hostHeader,
                    headers: headers
                ),
                "expected framing reject for \(method) \(path)"
            )
        }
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

    @MainActor
    func testMeshValidatorSSEAndZeroLocalModelPeerSelection() throws {
        // Allowed: Tailnet CGNAT, .ts.net, RFC1918 LAN, .local, loopback
        let ts = try SandruneMeshValidator.parseEndpoint("100.64.1.9:8081")
        XCTAssertEqual(ts.transport, .tailnet)
        XCTAssertEqual(ts.port, 8081)

        let magic = try SandruneMeshValidator.parseEndpoint("http://m4-air.tail1234.ts.net:8080")
        XCTAssertEqual(magic.transport, .tailnet)

        let lan = try SandruneMeshValidator.parseEndpoint("192.168.1.42:8080")
        XCTAssertEqual(lan.transport, .lan)

        // Rejected: cloud metadata, public internet, malformed IPv6, IPv4-mapped metadata, credentials in URL
        XCTAssertThrowsError(try SandruneMeshValidator.parseEndpoint("169.254.169.254:80"))
        XCTAssertThrowsError(try SandruneMeshValidator.parseEndpoint("8.8.8.8:8080"))
        XCTAssertThrowsError(try SandruneMeshValidator.parseEndpoint("https://evil.example:443"))
        XCTAssertThrowsError(try SandruneMeshValidator.parseEndpoint("http://user:pass@100.64.1.9:8080"))
        XCTAssertThrowsError(try SandruneMeshValidator.classifyHost("fd:1::1"))
        XCTAssertThrowsError(try SandruneMeshValidator.classifyHost("fe80::1"))
        XCTAssertThrowsError(try SandruneMeshValidator.classifyHost("fe80::1%eth0"))
        XCTAssertThrowsError(try SandruneMeshValidator.classifyHost("studio.local%2f"))
        XCTAssertThrowsError(try SandruneMeshValidator.classifyHost("::ffff:169.254.169.254"))
        XCTAssertEqual(try SandruneMeshValidator.classifyHost("fd7a:115c:a1e0::42").transport, .tailnet)
        XCTAssertEqual(try SandruneMeshValidator.classifyHost("fd12:3456:789a::1").transport, .lan)
        XCTAssertEqual(SandruneMeshValidator.peerID(host: "127.0.0.1", port: 8080), "peer-b678fa77dde4")
        XCTAssertEqual(SandruneMeshValidator.peerID(host: "192.168.1.42", port: 8080), "peer-3f52eec8f577")
        XCTAssertThrowsError(try SandruneMeshValidator.validateHTTPRequestFraming(
            method: "GET\r\nEvil: 1", path: "/health", hostHeader: "studio.local:8080", headers: [:]
        ))
        XCTAssertThrowsError(try SandruneMeshValidator.validateHTTPRequestFraming(
            method: "GET", path: "/health", hostHeader: "studio.local:8080", headers: ["Authorization": "Bearer a\r\nX-Inj: 1"]
        ))
        let pinnedLocal = try SandruneMeshValidator.resolveAndPinEndpoint(scheme: "http", host: "localhost", port: 8080)
        XCTAssertEqual(pinnedLocal.pinnedIP, "127.0.0.1")

        // SSE delta parser (including llama-server timings + finish_reason)
        let d1 = SandruneSSEDelta.parse(line: #"data: {"choices":[{"delta":{"content":"Hi","reasoning_content":"ok"},"finish_reason":"length"}],"usage":{"completion_tokens":2},"timings":{"predicted_n":282,"predicted_ms":11000.0,"cache_n":6}}"#)
        XCTAssertEqual(d1?.content, "Hi")
        XCTAssertEqual(d1?.reasoningContent, "ok")
        XCTAssertEqual(d1?.completionTokens, 2)
        XCTAssertEqual(d1?.predictedTokens, 282)
        XCTAssertEqual(d1?.predictedMs, 11000.0)
        XCTAssertEqual(d1?.cacheTokens, 6)
        XCTAssertEqual(d1?.finishReason, "length")
        XCTAssertEqual(d1?.isDone, false)

        let done = SandruneSSEDelta.parse(line: "data: [DONE]")
        XCTAssertEqual(done?.isDone, true)

        // Thinking-model composition & Turn 2 history stripping (prevents blank Turn 2 bubbles)
        let capped = SandruneRemoteChatClient.composeAssistantContent(
            reasoning: "step 1",
            content: "",
            hitLengthLimit: true
        )
        XCTAssertTrue(capped.contains("<think>"))
        XCTAssertTrue(capped.contains("Reached max token limit"))
        let combined = SandruneRemoteChatClient.composeAssistantContent(
            reasoning: "hidden trace",
            content: "Pong!",
            hitLengthLimit: false
        )
        XCTAssertEqual(SandruneRemoteChatClient.stripThinkingBlocks(combined), "Pong!")

        // Turn 2 payload preserves reasoning_content for Mamba-2/hybrid prefix cache and
        // omits temperature/top_p when nil so server sampling profiles govern.
        let split = SandruneRemoteChatClient.splitThinkingContent(combined)
        XCTAssertEqual(split.reasoning, "hidden trace")
        XCTAssertEqual(split.content, "Pong!")
        let turn2Payload = SandruneRemoteChatClient.buildChatPayload(
            model: "cascade-3-30b-a3b",
            draft: "Explain more",
            history: [
                SandruneChatMessage(role: .user, content: "ping"),
                SandruneChatMessage(role: .assistant, content: combined),
            ],
            maxTokens: 2048
        )
        XCTAssertNil(turn2Payload["temperature"])
        XCTAssertNil(turn2Payload["top_p"])
        let sentMsgs = turn2Payload["messages"] as? [[String: String]]
        XCTAssertEqual(sentMsgs?.count, 3)
        XCTAssertEqual(sentMsgs?[1]["content"], "Pong!")
        XCTAssertEqual(sentMsgs?[1]["reasoning_content"], "hidden trace")

        // Truncated Turn 1 banner must NEVER leak into Turn 2 assistant content, and inner whitespace must survive verbatim.
        let cappedWhitespace = SandruneRemoteChatClient.composeAssistantContent(
            reasoning: "  indented thought\n",
            content: "",
            hitLengthLimit: true
        )
        let cappedPayload = SandruneRemoteChatClient.buildChatPayload(
            model: "cascade-3-30b-a3b",
            draft: "retry",
            history: [SandruneChatMessage(role: .assistant, content: cappedWhitespace)],
            maxTokens: 512
        )
        let cappedMsgs = cappedPayload["messages"] as? [[String: String]]
        XCTAssertEqual(cappedMsgs?[0]["content"], "")
        XCTAssertEqual(cappedMsgs?[0]["reasoning_content"], "  indented thought\n")
        let customPayload = SandruneRemoteChatClient.buildChatPayload(
            model: "cascade-3-30b-a3b",
            draft: "Explain more",
            history: [],
            maxTokens: 2048,
            temperature: 0.3,
            topP: 0.85
        )
        XCTAssertEqual(customPayload["temperature"] as? Double ?? -1, 0.3, accuracy: 1e-4)
        XCTAssertEqual(customPayload["top_p"] as? Double ?? -1, 0.85, accuracy: 1e-4)

        // Default maxTokens gives thinking models room to close </think> on multi-turn chats
        let vm = SandruneMobileViewModel(models: [])
        XCTAssertGreaterThanOrEqual(vm.maxTokens, 1024)
        XCTAssertNil(vm.loadedModel)
        XCTAssertFalse(vm.hasActiveInferenceTarget)
        let peer = SandruneMeshPeer(
            name: "M4 Air",
            host: "100.64.1.9",
            port: 8081,
            transport: .tailnet,
            gpu: "Apple M4",
            models: ["qwen4-35b-a3b"],
            isOnline: true
        )
        vm.upsertDiscoveredPeer(peer)
        vm.selectMeshPeer(peer.id)
        XCTAssertTrue(vm.hasActiveInferenceTarget)
        XCTAssertTrue(vm.activeTargetLabel.contains("M4 Air"))
        XCTAssertTrue(vm.activeTargetLabel.contains("qwen4-35b-a3b"))
        vm.removeMeshPeer(id: peer.id)
        XCTAssertFalse(vm.hasActiveInferenceTarget)
    }

    @MainActor
    func testMeshSurfacesTopologyAndModelProbeFailures() async throws {
        // Site 1: topology fetch throws typed errors on invalid/forbidden endpoints instead of returning [].
        let badPort = await SandruneMeshValidator.fetchTopologyResult(host: "100.64.1.9", port: 0)
        if case .success = badPort {
            XCTFail("Expected invalid port to fail closed")
        }
        let badHost = await SandruneMeshValidator.fetchTopologyResult(host: "8.8.8.8", port: 8080)
        if case .success = badHost {
            XCTFail("Expected forbidden public host to fail closed")
        }
        XCTAssertThrowsError(try SandruneMeshValidator.parseTopologyPeersJSON(Data("{bad".utf8)))
        XCTAssertThrowsError(try SandruneMeshValidator.parseTopologyPeersJSON(Data("{}".utf8)))
        let parsedTopo = try SandruneMeshValidator.parseTopologyPeersJSON(
            Data(#"{"nodes":[{"name":"node-a","ip":"100.64.1.9","port":8081,"online":true,"models":["demo-q4"]}]}"#.utf8)
        )
        XCTAssertEqual(parsedTopo.count, 1)
        XCTAssertEqual(parsedTopo[0].activeModel, "demo-q4")

        // Sites 2 & 3: /v1/models JSON parse errors throw and peer modelProbeError surfaces in UI state.
        XCTAssertThrowsError(try SandruneRemoteChatClient.parseModelsJSON(Data("not-json".utf8)))
        XCTAssertThrowsError(try SandruneRemoteChatClient.parseModelsJSON(Data("{\"ok\":true}".utf8)))
        let parsedModels = try SandruneRemoteChatClient.parseModelsJSON(
            Data(#"{"data":[{"id":"model-a"},{"id":"model-b"}]}"#.utf8)
        )
        XCTAssertEqual(parsedModels, ["model-a", "model-b"])

        var peer = SandruneMeshPeer(
            name: "Pinned Node",
            host: "100.64.1.10",
            port: 8443,
            scheme: "https",
            transport: .tailnet,
            isOnline: true,
            modelProbeError: "Model list parse failed"
        )
        XCTAssertTrue(peer.displaySubtitle.contains("Model list parse failed"))

        // Codable backward compatibility when legacy JSON omits modelProbeError.
        let encoded = try JSONEncoder().encode(peer)
        let decoded = try JSONDecoder().decode(SandruneMeshPeer.self, from: encoded)
        XCTAssertEqual(decoded.modelProbeError, "Model list parse failed")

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
