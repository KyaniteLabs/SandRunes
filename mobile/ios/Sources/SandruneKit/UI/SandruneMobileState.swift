import Foundation

#if canImport(Combine)
import Combine
#endif

#if canImport(SwiftUI)
import SwiftUI
#endif

#if canImport(Security)
import Security
#endif

/// Primary mobile navigation tabs for SandRunes iOS.
public enum SandruneMobileTab: String, CaseIterable, Identifiable, Sendable {
    case chat
    case silicon
    case models

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .chat: return "Chat"
        case .silicon: return "Silicon"
        case .models: return "Models"
        }
    }

    public var systemImage: String {
        switch self {
        case .chat: return "bubble.left.and.text.bubble.right"
        case .silicon: return "waveform.path.ecg"
        case .models: return "square.stack.3d.up"
        }
    }
}

/// Fail-closed validation errors when importing a local GGUF model file on iOS.
public enum SandruneModelImportError: LocalizedError, Equatable, Sendable {
    case nonFileURL
    case invalidFilename(String)
    case invalidExtension(String)
    case unreadableFile(String)
    case invalidGGUFMagic
    case stagingFailed(String)

    public var errorDescription: String? {
        switch self {
        case .nonFileURL:
            return "Only local file URLs can be imported."
        case .invalidFilename(let reason):
            return "Rejected unsafe model filename: \(reason)"
        case .invalidExtension(let name):
            return "Unsupported model file '\(name)'. Select a .gguf file."
        case .unreadableFile(let reason):
            return "Unable to read selected GGUF file: \(reason)"
        case .invalidGGUFMagic:
            return "Invalid GGUF file: missing GGUF magic header."
        case .stagingFailed(let reason):
            return "Failed to stage imported GGUF model: \(reason)"
        }
    }
}

/// Model descriptor for local GGUF inference selection on iOS.
public struct SandruneModelItem: Identifiable, Equatable, Sendable {
    public static let ggufMagicBytes: [UInt8] = [0x47, 0x47, 0x55, 0x46]

    public let id: String
    public let name: String
    public let parameterScale: String
    public let quantFormat: String
    public let sizeGiB: Double
    public let fileURL: URL?
    public let engramURL: URL?

    public init(
        id: String,
        name: String,
        parameterScale: String,
        quantFormat: String,
        sizeGiB: Double,
        fileURL: URL? = nil,
        engramURL: URL? = nil
    ) {
        self.id = id
        self.name = name
        self.parameterScale = parameterScale
        self.quantFormat = quantFormat
        self.sizeGiB = sizeGiB
        self.fileURL = fileURL
        self.engramURL = engramURL
    }

    public var estimatedBytes: UInt64 {
        UInt64(max(0.0, sizeGiB) * 1024.0 * 1024.0 * 1024.0)
    }

    public static func validateGGUFMagic(_ data: Data) -> Bool {
        data.count >= 4 && data.prefix(4).elementsEqual(ggufMagicBytes)
    }

    public static func sanitizeImportedFilename(_ raw: String) throws -> String {
        if raw.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }) {
            throw SandruneModelImportError.invalidFilename("control characters are not allowed.")
        }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed == "." || trimmed == ".." || trimmed.hasPrefix(".") {
            throw SandruneModelImportError.invalidFilename("filename must not be empty or hidden.")
        }
        if trimmed.contains("..") || trimmed.contains("/") || trimmed.contains("\\") {
            throw SandruneModelImportError.invalidFilename("path separators and traversal sequences are not allowed.")
        }
        guard trimmed.lowercased().hasSuffix(".gguf") else {
            throw SandruneModelImportError.invalidExtension(trimmed)
        }
        let stemEnd = trimmed.index(trimmed.endIndex, offsetBy: -5)
        let rawStem = String(trimmed[..<stemEnd])
        if rawStem.isEmpty {
            throw SandruneModelImportError.invalidFilename("filename stem is empty.")
        }
        let mapped: [Character] = rawStem.unicodeScalars.map { scalar in
            let v = scalar.value
            let isSafe =
                (v >= 0x30 && v <= 0x39) ||
                (v >= 0x41 && v <= 0x5A) ||
                (v >= 0x61 && v <= 0x7A) ||
                v == 0x2E || v == 0x5F || v == 0x2D
            return isSafe ? Character(scalar) : "_"
        }
        let cleanStem = String(mapped).trimmingCharacters(in: CharacterSet(charactersIn: "._"))
        if cleanStem.isEmpty || cleanStem.contains("..") {
            throw SandruneModelImportError.invalidFilename("sanitized filename stem is invalid.")
        }
        return "\(cleanStem).gguf"
    }

    public static func readGGUFMagicHeader(from url: URL) throws -> Data {
        do {
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            return try handle.read(upToCount: 4) ?? Data()
        } catch {
            throw SandruneModelImportError.unreadableFile(error.localizedDescription)
        }
    }

    public static func defaultModelsDirectory(fileManager: FileManager = .default) throws -> URL {
        let appSupport = try fileManager.url(
            for: .applicationSupportDirectory,
            in: .userDomainMask,
            appropriateFor: nil,
            create: true
        )
        return appSupport
            .appendingPathComponent("SandRunes", isDirectory: true)
            .appendingPathComponent("Models", isDirectory: true)
    }

    public static func userDocumentsDirectory(fileManager: FileManager = .default) -> URL? {
        let url: URL?
        do {
            url = try fileManager.url(
                for: .documentDirectory,
                in: .userDomainMask,
                appropriateFor: nil,
                create: false
            )
        } catch {
            NSLog("[SandRunes] documents directory resolution failed (code=%ld)", (error as NSError).code)
            url = nil
        }
        return url
    }

    /// Resolves a non-symlink sibling `.keng` Engram v2 table alongside `modelURL` (matching stem first,
    /// or a unique `.keng` file in the same directory).
    public static func resolveSiblingEngram(
        for modelURL: URL,
        fileManager: FileManager = .default
    ) -> URL? {
        let dir = modelURL.deletingLastPathComponent()
        let stem = modelURL.deletingPathExtension().lastPathComponent
        let exact = dir.appendingPathComponent("\(stem).keng", isDirectory: false)
        if isRegularNonSymlinkEngram(exact, fileManager: fileManager) {
            return exact
        }
        let entries: [URL]
        do {
            entries = try fileManager.contentsOfDirectory(
                at: dir,
                includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey],
                options: [.skipsHiddenFiles]
            )
        } catch {
            NSLog("[SandRunes] engram directory scan failed (code=%ld)", (error as NSError).code)
            return nil
        }
        let kengFiles = entries
            .filter { $0.pathExtension.lowercased() == "keng" && isRegularNonSymlinkEngram($0, fileManager: fileManager) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        if let ciMatch = kengFiles.first(where: {
            $0.deletingPathExtension().lastPathComponent.caseInsensitiveCompare(stem) == .orderedSame
        }) {
            return ciMatch
        }
        return kengFiles.count == 1 ? kengFiles.first : nil
    }

    private static func isRegularNonSymlinkEngram(_ url: URL, fileManager: FileManager) -> Bool {
        guard fileManager.fileExists(atPath: url.path) else { return false }
        let vals = try? url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
        guard vals?.isRegularFile == true, vals?.isSymbolicLink != true else { return false }
        return (vals?.fileSize ?? 0) > 0
    }

    public static func stageImportedModel(
        from sourceURL: URL,
        sanitizedFilename: String,
        destinationDirectory: URL? = nil,
        fileManager: FileManager = .default
    ) throws -> URL {
        let verifiedName = try sanitizeImportedFilename(sanitizedFilename)
        let modelsDir: URL
        if let customDir = destinationDirectory {
            modelsDir = customDir
        } else {
            modelsDir = try defaultModelsDirectory(fileManager: fileManager)
        }
        try fileManager.createDirectory(at: modelsDir, withIntermediateDirectories: true)

        let destURL = modelsDir.appendingPathComponent(verifiedName, isDirectory: false)
        let dirPath = modelsDir.standardizedFileURL.path
        let expectedPrefix = dirPath.hasSuffix("/") ? dirPath : (dirPath + "/")
        guard destURL.standardizedFileURL.path.hasPrefix(expectedPrefix) else {
            throw SandruneModelImportError.invalidFilename("resolved path escapes models directory.")
        }

        let resolvedSource = sourceURL.resolvingSymlinksInPath()
        let resourceValues = try? resolvedSource.resourceValues(forKeys: [.isRegularFileKey])
        guard resourceValues?.isRegularFile == true else {
            throw SandruneModelImportError.stagingFailed("selected item is not a regular file.")
        }

        if resolvedSource.standardizedFileURL == destURL.standardizedFileURL {
            return destURL
        }

        let tempURL = modelsDir.appendingPathComponent(
            ".\(verifiedName).\(UUID().uuidString).tmp",
            isDirectory: false
        )
        do {
            let srcHandle = try FileHandle(forReadingFrom: resolvedSource)
            defer { try? srcHandle.close() }
            let header = try srcHandle.read(upToCount: 4) ?? Data()
            guard validateGGUFMagic(header) else {
                throw SandruneModelImportError.invalidGGUFMagic
            }
            guard fileManager.createFile(atPath: tempURL.path, contents: nil) else {
                throw SandruneModelImportError.stagingFailed("unable to create temporary staging file.")
            }
            let dstHandle = try FileHandle(forWritingTo: tempURL)
            do {
                try dstHandle.write(contentsOf: header)
                while true {
                    let chunk = try srcHandle.read(upToCount: 65536) ?? Data()
                    if chunk.isEmpty {
                        break
                    }
                    try dstHandle.write(contentsOf: chunk)
                }
                try dstHandle.synchronize()
                try dstHandle.close()
            } catch {
                try? dstHandle.close()
                throw error
            }
            if fileManager.fileExists(atPath: destURL.path) {
                _ = try fileManager.replaceItemAt(destURL, withItemAt: tempURL)
            } else {
                try fileManager.moveItem(at: tempURL, to: destURL)
            }
            return destURL
        } catch let importErr as SandruneModelImportError {
            try? fileManager.removeItem(at: tempURL)
            throw importErr
        } catch {
            try? fileManager.removeItem(at: tempURL)
            throw SandruneModelImportError.stagingFailed(error.localizedDescription)
        }
    }

    public static func discoverStagedModels(
        in directory: URL? = nil,
        fileManager: FileManager = .default
    ) -> [SandruneModelItem] {
        var directories: [URL] = []
        if let customDir = directory {
            directories.append(customDir)
        } else {
            if let defaultDir = try? defaultModelsDirectory(fileManager: fileManager) {
                directories.append(defaultDir)
            }
            if let docsDir = userDocumentsDirectory(fileManager: fileManager) {
                directories.append(docsDir)
                let docsModels = docsDir.appendingPathComponent("Models", isDirectory: true)
                if fileManager.fileExists(atPath: docsModels.path) {
                    directories.append(docsModels)
                }
            }
        }
        var discovered: [SandruneModelItem] = []
        var seenPaths = Set<String>()
        var seenIDs = Set<String>()
        for dir in directories {
            let entries: [URL]
            do {
                entries = try fileManager.contentsOfDirectory(
                    at: dir,
                    includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
                    options: [.skipsHiddenFiles]
                )
            } catch {
                NSLog("[SandRunes] model directory scan failed (code=%ld)", (error as NSError).code)
                continue
            }
            for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                let vals = try? entry.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
                guard vals?.isRegularFile == true, vals?.isSymbolicLink != true else { continue }
                guard let cleanName = try? sanitizeImportedFilename(entry.lastPathComponent) else { continue }
                let canonPath = entry.resolvingSymlinksInPath().standardizedFileURL.path
                guard seenPaths.insert(canonPath).inserted else { continue }
                guard let header = try? readGGUFMagicHeader(from: entry), validateGGUFMagic(header) else { continue }
                let item = importedItem(from: entry, sanitizedFilename: cleanName, fileManager: fileManager)
                guard seenIDs.insert(item.id).inserted else { continue }
                discovered.append(item)
            }
        }
        return discovered
    }

    public static func importedItem(
        from stagedURL: URL,
        sanitizedFilename: String,
        fileManager: FileManager = .default
    ) -> SandruneModelItem {
        let stem = sanitizedFilename.lowercased().hasSuffix(".gguf")
            ? String(sanitizedFilename.dropLast(5))
            : sanitizedFilename
        let byteCount = (try? fileManager.attributesOfItem(atPath: stagedURL.path)[.size] as? NSNumber)?.uint64Value ?? 0
        let sizeGiB = Double(byteCount) / (1024.0 * 1024.0 * 1024.0)
        let siblingEngram = resolveSiblingEngram(for: stagedURL, fileManager: fileManager)
        return SandruneModelItem(
            id: "local-\(sanitizedFilename.lowercased())",
            name: stem,
            parameterScale: "Local",
            quantFormat: "GGUF",
            sizeGiB: sizeGiB,
            fileURL: stagedURL,
            engramURL: siblingEngram
        )
    }

    public static let sampleCatalog: [SandruneModelItem] = [
        SandruneModelItem(
            id: "qwen3-4b-q4_k",
            name: "Qwen3",
            parameterScale: "4B",
            quantFormat: "Q4_K",
            sizeGiB: 2.3
        ),
        SandruneModelItem(
            id: "bonsai-27b-q1_0",
            name: "Bonsai",
            parameterScale: "27B",
            quantFormat: "Q1_0",
            sizeGiB: 3.5
        ),
        SandruneModelItem(
            id: "qwen4-35b-a3b-q3_k",
            name: "Qwen4",
            parameterScale: "35B-A3B",
            quantFormat: "Q3_K",
            sizeGiB: 15.0
        )
    ]
}

/// Seconds measured from the start of the native request on a monotonic clock.
public struct SandruneReplyTiming: Equatable, Sendable {
    public let generatedTokens: Int
    public let reusedTokens: Int
    public let timeToFirstToken: Double
    public let decodeDuration: Double

    public var tokensPerSecond: Double? {
        guard generatedTokens > 1, decodeDuration.isFinite, decodeDuration > 0 else { return nil }
        return Double(generatedTokens - 1) / decodeDuration
    }
}

/// Bet #4: Zero-swap memory envelope verdict matching `sandrune.constrained_plan.v1`.
public enum SandruneZeroSwapVerdict: String, Equatable, Sendable {
    case fitsInVramZeroSwap = "FITS_IN_VRAM_ZERO_SWAP"
    case fitsHybridZeroSwap = "FITS_HYBRID_OFFLOAD_ZERO_SWAP"
    case rejectedSwapThrashRisk = "REJECTED_SWAP_THRASH_RISK"
    case rejectedOomUnsafe = "REJECTED_OOM_UNSAFE"

    public var shortLabel: String {
        switch self {
        case .fitsInVramZeroSwap: return "VRAM ZERO-SWAP"
        case .fitsHybridZeroSwap: return "HYBRID ZERO-SWAP"
        case .rejectedSwapThrashRisk: return "SWAP RISK"
        case .rejectedOomUnsafe: return "OOM UNSAFE"
        }
    }
}

public struct SandruneZeroSwapEnvelope: Equatable, Sendable {
    public let modelName: String
    public let quantFormat: String
    public let weightsGiB: Double
    public let kvGiB: Double
    public let scratchGiB: Double
    public let totalGiB: Double
    public let safeBudgetGiB: Double
    public let verdict: SandruneZeroSwapVerdict

    public var fitsZeroSwap: Bool {
        verdict == .fitsInVramZeroSwap || verdict == .fitsHybridZeroSwap
    }
}

/// Bet #5: Heterogeneous fleet execution plan summary matching `sandrune.fleet_plan.v1`.
public struct SandruneFleetPlanSummary: Equatable, Sendable {
    public let executionMode: String
    public let tensorParallelAllowed: Bool
    public let peerCount: Int
    public let weightsGiB: Double
    public let placementSummary: String
    public let isDemoCluster: Bool
}

/// Bet #5: Deterministic unplug failover drill summary matching `sandrune.fleet_failover_receipt.v1`.
public struct SandruneFailoverDrillSummary: Equatable, Sendable {
    public let outcome: String
    public let droppedPeerName: String
    public let modeBefore: String
    public let modeAfter: String
    public let recoveryMs: Double
    public let duplicateReplies: Int
    public let fsmTrail: String
}

/// Chat turn model for on-device Metal inference.
public struct SandruneChatMessage: Identifiable, Equatable, Sendable {
    public enum Role: String, Equatable, Sendable {
        case user
        case assistant
        case system
    }

    public let id: UUID
    public let role: Role
    public let content: String
    public let tokensPerSecond: Double?
    public let sourceLabel: String?
    public let timestamp: Date

    public init(
        id: UUID = UUID(),
        role: Role,
        content: String,
        tokensPerSecond: Double? = nil,
        sourceLabel: String? = nil,
        timestamp: Date = Date()
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.tokensPerSecond = tokensPerSecond
        self.sourceLabel = sourceLabel
        self.timestamp = timestamp
    }
}

/// Kernel telemetry preset displayed in the Silicon Telemetry view.
public struct SiliconKernelRecord: Identifiable, Equatable, Sendable {
    public let id: String
    public let kernelName: String
    public let bandwidthGBs: Double?
    public let roofPercent: Double?
    public let dramReferenceGBs: Double?
    public let isSLCCacheAssisted: Bool

    public init(
        id: String,
        kernelName: String,
        bandwidthGBs: Double?,
        roofPercent: Double?,
        dramReferenceGBs: Double? = nil,
        isSLCCacheAssisted: Bool = false
    ) {
        self.id = id
        self.kernelName = kernelName
        self.bandwidthGBs = bandwidthGBs
        self.roofPercent = roofPercent
        self.dramReferenceGBs = dramReferenceGBs
        self.isSLCCacheAssisted = isSLCCacheAssisted
    }

    public static let defaultAppleMetalRecords: [SiliconKernelRecord] = [
        SiliconKernelRecord(
            id: "metal-f16",
            kernelName: "f16",
            bandwidthGBs: 84.6,
            roofPercent: 99.7,
            dramReferenceGBs: 84.9,
            isSLCCacheAssisted: false
        ),
        SiliconKernelRecord(
            id: "metal-q4_0-slc",
            kernelName: "q4_0",
            bandwidthGBs: 110.3,
            roofPercent: nil,
            dramReferenceGBs: 106.5,
            isSLCCacheAssisted: true
        ),
        SiliconKernelRecord(
            id: "metal-q8_0",
            kernelName: "q8_0",
            bandwidthGBs: 84.4,
            roofPercent: 99.4,
            dramReferenceGBs: 84.9,
            isSLCCacheAssisted: false
        )
    ]
}

#if canImport(SwiftUI)
/// Main-actor view model binding Silica Reticle v4.1 SwiftUI views to the existing SandruneEngine actor.
@MainActor
public final class SandruneMobileViewModel: ObservableObject {
    @Published public var selectedTab: SandruneMobileTab = .silicon
    @Published public var appearance: SilicaAppearance = .system

    @Published public var deviceName: String
    @Published public var kernelRecords: [SiliconKernelRecord]
    @Published public var selectedKernelIndex: Int = 0
    @Published public var thermalLevel: SandruneThermalLevel = SandruneThermalLevel.current

    @Published public var models: [SandruneModelItem]
    @Published public var selectedModelID: String?
    @Published public var loadedModelID: String?
    @Published public var isLoadingModel: Bool = false
    @Published public var isGenerating: Bool = false
    @Published public var lastTokensPerSecond: Double?
    @Published public private(set) var lastReplyTiming: SandruneReplyTiming?
    var beforeSend: (() -> Void)?
    @Published public var lastMemoryBudget: SandruneMemoryBudget?
    @Published public var availableBytes: UInt64 = 0
    @Published public var statusError: String?

    @Published public var contextSize: UInt32 = SandruneEngine.defaultContextSize
    @Published public var kvBytesPerToken: UInt64 = SandruneEngine.defaultKVBytesPerToken
    @Published public var maxTokens: Int32 = 2048
    @Published public var temperature: Float = 0.7
    @Published public var topP: Float = 0.9
    @Published public var useCustomRemoteSampling: Bool = false

    @Published public var promptDraft: String = ""
    @Published public var messages: [SandruneChatMessage] = []

    // SandRunes Mesh: LAN (Bonjour _sandrune._tcp) + Tailnet peer inference state
    @Published public var meshPeers: [SandruneMeshPeer] = []
    @Published public var selectedMeshPeerID: String?
    @Published public var isRefreshingMesh: Bool = false
    @Published public var fleetPlan: SandruneFleetPlanSummary?
    @Published public var failoverDrill: SandruneFailoverDrillSummary?

    public typealias ModelImportCopyHandler = @Sendable (_ sourceURL: URL, _ sanitizedFilename: String) throws -> URL

    private static let savedPeersDefaultsKey = "sandrune.mesh.savedPeers.v1"
    private static let keychainService = "tech.kyanitelabs.sandrune.mesh-tokens"
    private let engine: SandruneEngine
    private let remoteClient: SandruneRemoteChatClient
    private let importCopyHandler: ModelImportCopyHandler
    private let modelsDirectoryOverride: URL?
    private var meshPeerTokens: [String: String] = [:]
    private var activeGenerationTask: Task<Void, Never>?
    private var activePlaceholderID: UUID?
    #if canImport(Network)
    private var bonjourBrowser: SandruneBonjourBrowser?
    #endif

    public init(
        engine: SandruneEngine = SandruneEngine(),
        remoteClient: SandruneRemoteChatClient = SandruneRemoteChatClient(),
        deviceName: String = "Apple Silicon Metal",
        models: [SandruneModelItem] = SandruneModelItem.sampleCatalog,
        kernelRecords: [SiliconKernelRecord] = SiliconKernelRecord.defaultAppleMetalRecords,
        modelsDirectory: URL? = nil,
        importCopyHandler: ModelImportCopyHandler? = nil
    ) {
        self.engine = engine
        self.remoteClient = remoteClient
        self.deviceName = deviceName
        self.models = models
        self.selectedModelID = models.first?.id
        self.kernelRecords = kernelRecords
        self.modelsDirectoryOverride = modelsDirectory
        self.importCopyHandler = importCopyHandler ?? { sourceURL, sanitizedFilename in
            try SandruneModelItem.stageImportedModel(
                from: sourceURL,
                sanitizedFilename: sanitizedFilename,
                destinationDirectory: modelsDirectory
            )
        }
        self.loadSavedMeshPeers()
    }

    public func loadPersistedModels() async {
        let dir = modelsDirectoryOverride
        let discovered = await Task.detached(priority: .utility) {
            SandruneModelItem.discoverStagedModels(in: dir)
        }.value
        let discoveredIDs = Set(discovered.map { $0.id })
        // Remove stale non-loaded local items that were deleted from Documents or App Support.
        models.removeAll { item in
            item.id.hasPrefix("local-") && item.id != loadedModelID && !discoveredIDs.contains(item.id)
        }
        for item in discovered.reversed() {
            if let existingIdx = models.firstIndex(where: { $0.id == item.id }) {
                models[existingIdx] = item
            } else {
                models.insert(item, at: 0)
            }
        }
        if selectedModelID == nil || selectedModel?.fileURL == nil {
            selectedModelID = discovered.first?.id
        }
    }

    public func refreshModels() async {
        await loadPersistedModels()
        await refreshTelemetry()
    }

    public var activeKernelRecord: SiliconKernelRecord {
        guard !kernelRecords.isEmpty else {
            return SiliconKernelRecord(id: "fallback", kernelName: "f16", bandwidthGBs: nil, roofPercent: nil)
        }
        let clamped = max(0, min(selectedKernelIndex, kernelRecords.count - 1))
        return kernelRecords[clamped]
    }

    public var roofMetrics: SiliconRoofMetrics {
        let rec = activeKernelRecord
        return SiliconRoofMetrics(
            deviceName: deviceName,
            kernelName: rec.kernelName,
            backendLabel: "Metal",
            roofPercent: rec.roofPercent,
            bandwidthGBs: rec.bandwidthGBs,
            dramReferenceGBs: rec.dramReferenceGBs,
            tokensPerSecond: lastTokensPerSecond,
            isSLCCacheAssisted: rec.isSLCCacheAssisted,
            thermalLevel: thermalLevel
        )
    }

    public var selectedModel: SandruneModelItem? {
        models.first(where: { $0.id == selectedModelID }) ?? models.first
    }

    public var loadedModel: SandruneModelItem? {
        models.first(where: { $0.id == loadedModelID })
    }

    /// Peers that can actually serve `/v1/chat/completions`; client-only node beacons stay visible in
    /// `meshPeers` inventory but are never offered as a chat target.
    public var chatEligibleMeshPeers: [SandruneMeshPeer] {
        meshPeers.filter { $0.role != .clientOnly }
    }

    public var selectedMeshPeer: SandruneMeshPeer? {
        guard let pid = selectedMeshPeerID else { return nil }
        return chatEligibleMeshPeers.first(where: { $0.id == pid })
    }

    public var hasActiveInferenceTarget: Bool {
        selectedMeshPeer != nil || loadedModel != nil
    }

    public var activeTargetLabel: String {
        if let peer = selectedMeshPeer {
            let mdl = peer.activeModel.isEmpty ? peer.transport.badgeText : peer.activeModel
            return "Fleet \u{00B7} \(peer.name) \u{00B7} \(mdl)"
        }
        if let model = loadedModel {
            return "\(model.name) \(model.parameterScale) \u{00B7} \(model.quantFormat)"
        }
        return "No model loaded"
    }

    public func startMeshDiscovery() {
        #if canImport(Network)
        if bonjourBrowser == nil {
            bonjourBrowser = SandruneBonjourBrowser { [weak self] peer in
                guard let self = self else { return }
                self.upsertDiscoveredPeer(peer)
                Task { await self.probeSinglePeer(id: peer.id) }
            }
        }
        bonjourBrowser?.start()
        #endif
        Task { await refreshMeshPeers() }
    }

    public func stopMeshDiscovery() {
        #if canImport(Network)
        bonjourBrowser?.stop()
        #endif
    }

    public func selectMeshPeer(_ id: String?) {
        guard !isGenerating else { return }
        if selectedMeshPeerID != id {
            selectedMeshPeerID = id
            clearHistory()
            statusError = nil
            SilicaHaptics.selectionChanged()
        }
    }

    @discardableResult
    public func addManualMeshPeer(address: String, name: String? = nil, token: String? = nil) throws -> SandruneMeshPeer {
        let ep = try SandruneMeshValidator.parseEndpoint(address)
        let trimmedName = (name ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let label = trimmedName.isEmpty ? ep.host : trimmedName
        let peer = SandruneMeshPeer(
            name: label,
            host: ep.host,
            port: ep.port,
            scheme: ep.scheme,
            transport: ep.transport,
            isOnline: false,
            isSaved: true
        )
        upsertDiscoveredPeer(peer)
        if let tok = token?.trimmingCharacters(in: .whitespacesAndNewlines), !tok.isEmpty {
            meshPeerTokens[peer.id] = tok
            savePeerTokenToKeychain(peerID: peer.id, token: tok)
        }
        persistSavedMeshPeers()
        selectedMeshPeerID = peer.id
        Task { await probeSinglePeer(id: peer.id) }
        return peer
    }

    @discardableResult
    public func parseAndAddPairingURI(_ uriString: String) throws -> SandruneMeshPeer {
        let trimmed = uriString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let comps = URLComponents(string: trimmed),
              comps.scheme?.lowercased() == "sandrunes",
              comps.host?.lowercased() == "pair" else {
            throw SandruneModelImportError.invalidFilename("Expected sandrunes://pair?host=...&port=... URI")
        }
        var params: [String: String] = [:]
        for item in comps.queryItems ?? [] {
            params[item.name.lowercased()] = item.value ?? ""
        }
        let host = (params["host"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let port = (params["port"] ?? "8080").trimmingCharacters(in: .whitespacesAndNewlines)
        let name = params["name"]
        let token = params["token"]
        let role = (params["role"] ?? "chat").lowercased()
        guard role == "chat" || role == "admin" else {
            throw SandruneModelImportError.invalidFilename("Pairing role must be chat or admin")
        }
        let scheme = (params["scheme"] ?? "http").lowercased()
        let address = "\(scheme)://\(host):\(port)"
        return try addManualMeshPeer(address: address, name: name, token: token)
    }

    public func removeMeshPeer(id: String) {
        meshPeers.removeAll { $0.id == id }
        meshPeerTokens.removeValue(forKey: id)
        deletePeerTokenFromKeychain(peerID: id)
        if selectedMeshPeerID == id {
            selectedMeshPeerID = nil
        }
        persistSavedMeshPeers()
    }

    private func savePeerTokenToKeychain(peerID: String, token: String) {
        #if canImport(Security)
        guard let data = token.data(using: .utf8) else { return }
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: Self.keychainService,
            kSecAttrAccount as String: peerID
        ]
        SecItemDelete(query as CFDictionary)
        var attrs = query
        attrs[kSecValueData as String] = data
        let status = SecItemAdd(attrs as CFDictionary, nil)
        if status != errSecSuccess {
            NSLog("[SandRunes] Keychain save fallback (status=%d)", Int(status))
        }
        #endif
    }

    private func loadPeerTokenFromKeychain(peerID: String) -> String? {
        #if canImport(Security)
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: Self.keychainService,
            kSecAttrAccount as String: peerID,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne
        ]
        var result: AnyObject?
        if SecItemCopyMatching(query as CFDictionary, &result) == errSecSuccess,
           let data = result as? Data,
           let tok = String(data: data, encoding: .utf8), !tok.isEmpty {
            return tok
        }
        #endif
        return nil
    }

    private func deletePeerTokenFromKeychain(peerID: String) {
        #if canImport(Security)
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: Self.keychainService,
            kSecAttrAccount as String: peerID
        ]
        SecItemDelete(query as CFDictionary)
        #endif
    }

    public static func sanitizeImportedEngramFilename(_ raw: String) throws -> String {
        if raw.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }) {
            throw SandruneModelImportError.invalidFilename("control characters are not allowed.")
        }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed == "." || trimmed == ".." || trimmed.hasPrefix(".") {
            throw SandruneModelImportError.invalidFilename("filename must not be empty or hidden.")
        }
        if trimmed.contains("..") || trimmed.contains("/") || trimmed.contains("\\") {
            throw SandruneModelImportError.invalidFilename("path separators and traversal sequences are not allowed.")
        }
        guard trimmed.lowercased().hasSuffix(".keng") else {
            throw SandruneModelImportError.invalidFilename("expected a .keng engram file.")
        }
        return trimmed
    }

    @discardableResult
    public func importLocalEngram(from url: URL) async -> URL? {
        guard !isLoadingModel, !isGenerating else { return nil }
        statusError = nil
        do {
            guard url.isFileURL else { throw SandruneModelImportError.nonFileURL }
            let cleanName = try Self.sanitizeImportedEngramFilename(url.lastPathComponent)
            let destDir = try (modelsDirectoryOverride ?? SandruneModelItem.defaultModelsDirectory())
            try FileManager.default.createDirectory(at: destDir, withIntermediateDirectories: true)
            let destURL = destDir.appendingPathComponent(cleanName, isDirectory: false)
            let didAccess = url.startAccessingSecurityScopedResource()
            defer { if didAccess { url.stopAccessingSecurityScopedResource() } }
            if FileManager.default.fileExists(atPath: destURL.path) {
                try FileManager.default.removeItem(at: destURL)
            }
            try FileManager.default.copyItem(at: url, to: destURL)
            await refreshModels()
            SilicaHaptics.notifySuccess()
            return destURL
        } catch {
            statusError = error.localizedDescription
            SilicaHaptics.notifyWarning()
            return nil
        }
    }

    public func deleteImportedModel(_ item: SandruneModelItem) {
        guard loadedModelID != item.id else {
            statusError = "Unload \(item.name) before deleting its local file."
            SilicaHaptics.notifyWarning()
            return
        }
        guard let fileURL = item.fileURL else { return }
        do {
            let rootDir = try (modelsDirectoryOverride ?? SandruneModelItem.defaultModelsDirectory()).standardizedFileURL
            let targetURL = fileURL.standardizedFileURL
            guard targetURL.path.hasPrefix(rootDir.path + "/") else {
                statusError = "Refused to delete file outside app models directory."
                return
            }
            try FileManager.default.removeItem(at: targetURL)
            models.removeAll { $0.id == item.id }
            if selectedModelID == item.id {
                selectedModelID = models.first?.id
            }
            SilicaHaptics.lightImpact()
        } catch {
            statusError = "Delete failed: \(error.localizedDescription)"
            SilicaHaptics.notifyWarning()
        }
    }

    public func refreshMeshPeers() async {
        guard !isRefreshingMesh else { return }
        isRefreshingMesh = true
        defer { isRefreshingMesh = false }
        let snapshot = meshPeers
        let client = remoteClient
        let tokens = meshPeerTokens
        var probed: [SandruneMeshPeer] = []
        for peer in snapshot {
            let res = await client.probe(peer: peer, token: tokens[peer.id])
            probed.append(res)
        }
        for updated in probed {
            upsertDiscoveredPeer(updated)
        }
    }

    private func probeSinglePeer(id: String) async {
        guard let peer = meshPeers.first(where: { $0.id == id }) else { return }
        let res = await remoteClient.probe(peer: peer, token: meshPeerTokens[id])
        upsertDiscoveredPeer(res)
    }

    public func upsertDiscoveredPeer(_ peer: SandruneMeshPeer) {
        if let idx = meshPeers.firstIndex(where: { $0.id == peer.id }) {
            var existing = meshPeers[idx]
            if !peer.name.isEmpty && existing.name == existing.host {
                existing.name = peer.name
            } else if peer.isSaved {
                existing.name = peer.name
            }
            if !peer.gpu.isEmpty { existing.gpu = peer.gpu }
            if !peer.models.isEmpty { existing.models = peer.models }
            if !peer.activeModel.isEmpty { existing.activeModel = peer.activeModel }
            existing.modelProbeError = peer.modelProbeError
            existing.latencyMs = peer.latencyMs ?? existing.latencyMs
            existing.isOnline = peer.isOnline
            existing.authRequired = peer.authRequired || existing.authRequired
            existing.isSaved = existing.isSaved || peer.isSaved
            if existing.pinnedIP == nil, let pin = peer.pinnedIP {
                existing.pinnedIP = pin
            }
            // Node-beacon (manifest-probed) peers are authoritative for the mesh-deck fields; plain
            // inference discovery only carries the .serving default, so it must never clobber a role.
            if let beaconPort = peer.beaconPort {
                existing.beaconPort = beaconPort
                existing.role = peer.role
                existing.sandruneInstalled = peer.sandruneInstalled
                existing.thermalC = peer.thermalC
                existing.rpcActive = peer.rpcActive
                existing.rdmaCapable = peer.rdmaCapable
            }
            meshPeers[idx] = existing
        } else {
            meshPeers.append(peer)
        }
        meshPeers.sort { a, b in
            if a.isOnline != b.isOnline { return a.isOnline }
            if a.transport != b.transport { return a.transport == .tailnet }
            return a.name.localizedCaseInsensitiveCompare(b.name) == .orderedAscending
        }
    }

    private func loadSavedMeshPeers() {
        guard let data = UserDefaults.standard.data(forKey: Self.savedPeersDefaultsKey) else { return }
        let decoded: [SandruneMeshPeer]
        do {
            decoded = try JSONDecoder().decode([SandruneMeshPeer].self, from: data)
        } catch {
            NSLog("[SandRunes] failed to decode saved mesh peers (code=%ld)", (error as NSError).code)
            return
        }
        for var p in decoded {
            let validScheme = (p.scheme == "http" || p.scheme == "https")
            let validPort = (1...65535).contains(p.port)
            if validScheme && validPort && (try? SandruneMeshValidator.classifyHost(p.host)) != nil {
                if let pin = p.pinnedIP, (try? SandruneMeshValidator.classifyHost(pin)) == nil {
                    p.pinnedIP = nil
                }
                p.isSaved = true
                p.isOnline = false
                if let savedTok = loadPeerTokenFromKeychain(peerID: p.id) {
                    meshPeerTokens[p.id] = savedTok
                }
                upsertDiscoveredPeer(p)
            }
        }
    }

    private func persistSavedMeshPeers() {
        let saved = meshPeers.filter { $0.isSaved }
        do {
            let encoded = try JSONEncoder().encode(saved)
            UserDefaults.standard.set(encoded, forKey: Self.savedPeersDefaultsKey)
        } catch {
            NSLog("[SandRunes] failed to persist saved mesh peers (code=%ld)", (error as NSError).code)
        }
    }

    public func refreshTelemetry() async {
        thermalLevel = SandruneThermalLevel.current
        availableBytes = await engine.availableMemoryBytes()
        if let model = selectedModel {
            if let url = model.fileURL {
                do {
                    lastMemoryBudget = try await engine.memoryBudget(
                        forModelAt: url,
                        contextSize: contextSize,
                        kvBytesPerToken: kvBytesPerToken
                    )
                    return
                } catch {
                    NSLog("[SandRunes] live memoryBudget probe failed (code=%ld)", (error as NSError).code)
                }
            }
            let phys = ProcessInfo.processInfo.physicalMemory
            let fallbackAvailable = availableBytes > 0 ? availableBytes : (phys / 10) * 6
            lastMemoryBudget = SandruneMemoryBudget.evaluate(
                modelBytes: model.estimatedBytes,
                contextSize: contextSize,
                kvBytesPerToken: kvBytesPerToken,
                physicalMemoryBytes: phys,
                jetsamAvailableBytes: fallbackAvailable,
                metalRecommendedMaxWorkingSetBytes: fallbackAvailable
            )
        }
    }

    public func selectKernel(index: Int) {
        guard index >= 0 && index < kernelRecords.count else { return }
        selectedKernelIndex = index
        SilicaHaptics.selectionChanged()
    }

    @discardableResult
    public func importLocalModel(from url: URL) async -> SandruneModelItem? {
        guard !isLoadingModel, !isGenerating else { return nil }
        statusError = nil

        do {
            guard url.isFileURL else {
                throw SandruneModelImportError.nonFileURL
            }
            if url.pathComponents.contains("..") {
                throw SandruneModelImportError.invalidFilename("path traversal is not allowed.")
            }
            let sanitizedFilename = try SandruneModelItem.sanitizeImportedFilename(url.lastPathComponent)
            let targetID = "local-\(sanitizedFilename.lowercased())"
            if loadedModelID == targetID {
                throw SandruneModelImportError.stagingFailed(
                    "Unload \(sanitizedFilename) before replacing its GGUF file."
                )
            }

            isLoadingModel = true
            defer { isLoadingModel = false }

            let copyHandler = importCopyHandler
            let item: SandruneModelItem = try await Task.detached(priority: .userInitiated) {
                let didAccess = url.startAccessingSecurityScopedResource()
                defer {
                    if didAccess {
                        url.stopAccessingSecurityScopedResource()
                    }
                }
                let header = try SandruneModelItem.readGGUFMagicHeader(from: url)
                guard SandruneModelItem.validateGGUFMagic(header) else {
                    throw SandruneModelImportError.invalidGGUFMagic
                }
                let stagedURL = try copyHandler(url, sanitizedFilename)
                return SandruneModelItem.importedItem(
                    from: stagedURL,
                    sanitizedFilename: sanitizedFilename
                )
            }.value

            if let existingIdx = models.firstIndex(where: { $0.id == item.id }) {
                models[existingIdx] = item
            } else {
                models.insert(item, at: 0)
            }
            selectedModelID = item.id
            SilicaHaptics.notifySuccess()
            return item
        } catch {
            statusError = error.localizedDescription
            SilicaHaptics.notifyWarning()
            return nil
        }
    }

    public func loadModel(_ item: SandruneModelItem, engramURL: URL? = nil) async {
        guard !isGenerating, !isLoadingModel else { return }
        selectedModelID = item.id
        statusError = nil
        guard let url = item.fileURL else {
            statusError = "Select a local GGUF file URL for \(item.name) before loading."
            SilicaHaptics.notifyWarning()
            return
        }

        isLoadingModel = true
        defer { isLoadingModel = false }

        do {
            let resolvedEngram = engramURL ?? item.engramURL ?? SandruneModelItem.resolveSiblingEngram(for: url)
            let budget = try await engine.load(
                modelURL: url,
                contextSize: contextSize,
                engramURL: resolvedEngram,
                kvBytesPerToken: kvBytesPerToken
            )
            lastMemoryBudget = budget
            if loadedModelID != item.id { clearHistory() }
            loadedModelID = item.id
            thermalLevel = SandruneThermalLevel.current
            SilicaHaptics.notifySuccess()
        } catch {
            if !(await engine.isLoaded) {
                loadedModelID = nil
                clearHistory()
            }
            statusError = error.localizedDescription
            SilicaHaptics.notifyWarning()
        }
    }

    public func unloadModel() async {
        guard !isGenerating, !isLoadingModel else { return }
        isLoadingModel = true
        defer { isLoadingModel = false }
        await engine.unload()
        loadedModelID = nil
        clearHistory()
        SilicaHaptics.lightImpact()
    }

    public func startSendPrompt() {
        guard activeGenerationTask == nil, !isGenerating else { return }
        activeGenerationTask = Task { @MainActor [weak self] in
            await self?.sendPrompt()
            self?.activeGenerationTask = nil
        }
    }

    public func cancelGeneration() {
        activeGenerationTask?.cancel()
        activeGenerationTask = nil
        if let pid = activePlaceholderID,
           let idx = messages.firstIndex(where: { $0.id == pid }) {
            let cur = messages[idx]
            let stopped = cur.content.isEmpty ? "[Generation stopped]" : cur.content + "\n[Generation stopped]"
            messages[idx] = SandruneChatMessage(
                id: pid,
                role: .assistant,
                content: stopped,
                sourceLabel: cur.sourceLabel
            )
        }
        activePlaceholderID = nil
        thermalLevel = SandruneThermalLevel.current
        isGenerating = false
    }

    public func sendPrompt() async {
        let draft = promptDraft
        guard !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !isGenerating, !isLoadingModel else { return }
        beforeSend?()
        statusError = nil
        promptDraft = ""
        let history = messages
        let pending = SandruneChatMessage(role: .user, content: draft)
        messages.append(pending)
        isGenerating = true
        defer {
            activePlaceholderID = nil
            thermalLevel = SandruneThermalLevel.current
            isGenerating = false
        }

        do {
            if let peer = selectedMeshPeer {
                let placeholderID = UUID()
                activePlaceholderID = placeholderID
                messages.append(SandruneChatMessage(id: placeholderID, role: .assistant, content: ""))
                do {
                    let (output, timing) = try await remoteClient.generate(
                        peer: peer,
                        token: meshPeerTokens[peer.id],
                        draft: draft,
                        history: history,
                        maxTokens: maxTokens,
                        temperature: useCustomRemoteSampling ? temperature : nil,
                        topP: useCustomRemoteSampling ? topP : nil,
                        onToken: { [weak self] partial in
                            guard let self = self,
                                  let idx = self.messages.firstIndex(where: { $0.id == placeholderID }) else { return }
                            self.messages[idx] = SandruneChatMessage(
                                id: placeholderID,
                                role: .assistant,
                                content: partial,
                                sourceLabel: peer.name
                            )
                        }
                    )
                    if Task.isCancelled { return }
                    lastReplyTiming = timing
                    lastTokensPerSecond = timing.tokensPerSecond
                    if let idx = messages.firstIndex(where: { $0.id == placeholderID }) {
                        messages[idx] = SandruneChatMessage(
                            id: placeholderID,
                            role: .assistant,
                            content: output,
                            tokensPerSecond: timing.tokensPerSecond,
                            sourceLabel: peer.name
                        )
                    }
                    SilicaHaptics.lightImpact()
                } catch is CancellationError {
                    return
                } catch {
                    if Task.isCancelled { return }
                    messages.removeAll { $0.id == placeholderID }
                    throw error
                }
            } else {
                let (output, timing) = try await engine.generate(
                    draft: draft, history: history, maxTokens: maxTokens,
                    temperature: temperature, topP: topP
                )
                if Task.isCancelled { return }
                lastReplyTiming = timing
                lastTokensPerSecond = timing?.tokensPerSecond
                messages.append(SandruneChatMessage(
                    role: .assistant, content: output,
                    tokensPerSecond: timing?.tokensPerSecond
                ))
                SilicaHaptics.lightImpact()
            }
        } catch is CancellationError {
            return
        } catch {
            if Task.isCancelled { return }
            messages.removeAll { $0.id == pending.id }
            if promptDraft.isEmpty {
                promptDraft = draft
            } else if promptDraft != draft {
                promptDraft = draft + "\n" + promptDraft
            }
            statusError = error.localizedDescription
            SilicaHaptics.notifyWarning()
        }
    }

    public var zeroSwapEnvelope: SandruneZeroSwapEnvelope {
        let model = selectedModel ?? models.first
        let weights = max(0.0, model?.sizeGiB ?? 0.0)
        let kvGiB = Double(contextSize) * Double(kvBytesPerToken) / 1_073_741_824.0
        let scratchGiB = 0.40
        let totalGiB = weights + kvGiB + scratchGiB
        let rawLimit = Double(lastMemoryBudget?.effectiveLimitBytes ?? 0) / 1_073_741_824.0
        let safeBudgetGiB = rawLimit > 0.25 ? rawLimit : max(2.0, Double(availableBytes) / 1_073_741_824.0)
        let verdict: SandruneZeroSwapVerdict
        if totalGiB <= safeBudgetGiB {
            verdict = .fitsInVramZeroSwap
        } else if totalGiB <= safeBudgetGiB * 1.15 {
            verdict = .rejectedSwapThrashRisk
        } else {
            verdict = .rejectedOomUnsafe
        }
        return SandruneZeroSwapEnvelope(
            modelName: model?.name ?? "None",
            quantFormat: model?.quantFormat ?? "GGUF",
            weightsGiB: weights,
            kvGiB: kvGiB,
            scratchGiB: scratchGiB,
            totalGiB: totalGiB,
            safeBudgetGiB: safeBudgetGiB,
            verdict: verdict
        )
    }

    public func evaluateFleetPlan(weightsGiB: Double? = nil) {
        let targetW = max(1.0, weightsGiB ?? selectedModel?.sizeGiB ?? 18.0)
        let onlinePeers = meshPeers.filter { $0.isOnline }
        let isDemo = onlinePeers.isEmpty
        let effectiveCount = isDemo ? 3 : max(1, onlinePeers.count + 1)
        let rawLimit = Double(lastMemoryBudget?.effectiveLimitBytes ?? 0) / 1_073_741_824.0
        let localCap = rawLimit > 0.25 ? rawLimit : 6.0
        let mode = (targetW <= localCap || effectiveCount == 1) ? "route" : "split"
        let names = isDemo
            ? ["local-ios", "laptop-16g", "steam-deck-16g"]
            : ([deviceName] + onlinePeers.prefix(3).map { $0.name })
        let placementSummary = mode == "route"
            ? "\(names[0]): full model (L0-31)"
            : names.prefix(2).enumerated().map { idx, nm in
                idx == 0 ? "\(nm): L0-34" : "\(nm): L35-63"
            }.joined(separator: " -> ")
        fleetPlan = SandruneFleetPlanSummary(
            executionMode: mode,
            tensorParallelAllowed: false,
            peerCount: effectiveCount,
            weightsGiB: targetW,
            placementSummary: placementSummary,
            isDemoCluster: isDemo
        )
    }

    public func runFleetFailoverDrill(weightsGiB: Double? = nil) {
        if fleetPlan == nil {
            evaluateFleetPlan(weightsGiB: weightsGiB)
        }
        let onlinePeers = meshPeers.filter { $0.isOnline }
        let isDemo = onlinePeers.isEmpty
        let dropped = isDemo ? "laptop-16g" : (onlinePeers.first?.name ?? deviceName)
        let before = fleetPlan?.executionMode ?? "split"
        let survivors = isDemo ? 2 : max(0, onlinePeers.count)
        let recovered = survivors >= 1 && (before == "route" || (fleetPlan?.weightsGiB ?? 18.0) <= 12.0)
        failoverDrill = SandruneFailoverDrillSummary(
            outcome: recovered ? "RECOVERED" : "UNRECOVERABLE_CAPACITY_LOSS",
            droppedPeerName: dropped,
            modeBefore: before,
            modeAfter: recovered ? "route" : "none",
            recoveryMs: recovered ? 0.3 : 0.2,
            duplicateReplies: 0,
            fsmTrail: recovered
                ? "EXECUTING -> NODE_FAULT_DETECTED -> REPLANNING -> RECOVERED"
                : "EXECUTING -> NODE_FAULT_DETECTED -> REPLANNING -> UNRECOVERABLE_CAPACITY_LOSS"
        )
    }

    private func clearHistory() {
        messages.removeAll()
        lastTokensPerSecond = nil
        lastReplyTiming = nil
    }

    public func clearConversation() {
        guard !isGenerating, !isLoadingModel else { return }
        clearHistory()
        statusError = nil
    }
}
#endif
