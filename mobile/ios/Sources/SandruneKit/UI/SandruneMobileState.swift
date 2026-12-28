import Foundation
#if canImport(Darwin)
import Darwin
#endif

#if canImport(Combine)
import Combine
#endif
#if canImport(SwiftUI)
import SwiftUI
#endif
#if canImport(Security)
import Security
#endif

private let gibFactor: Double = 1024.0 * 1024.0 * 1024.0

// Local file identity is a race fence, not cryptographic checkpoint provenance.
struct SandruneFileIdentity: Equatable, Sendable {
    let device: UInt64, inode: UInt64, size: UInt64
    let mtimeSeconds: Int64, mtimeNanos: Int64, ctimeSeconds: Int64, ctimeNanos: Int64

    #if canImport(Darwin)
    init(_ value: stat) throws {
        guard (value.st_mode & S_IFMT) == S_IFREG, value.st_size >= 4 else { throw Self.changed }
        device = UInt64(bitPattern: Int64(value.st_dev)); inode = UInt64(value.st_ino); size = UInt64(value.st_size)
        mtimeSeconds = Int64(value.st_mtimespec.tv_sec); mtimeNanos = Int64(value.st_mtimespec.tv_nsec)
        ctimeSeconds = Int64(value.st_ctimespec.tv_sec); ctimeNanos = Int64(value.st_ctimespec.tv_nsec)
    }
    #endif
    static var changed: SandruneModelImportError { .stagingFailed("Selected file identity changed or is unavailable. Select again.") }
    static func capture(_ url: URL) throws -> Self {
        #if canImport(Darwin)
        var value = stat()
        guard url.isFileURL, lstat(url.path, &value) == 0 else { throw changed }
        return try Self(value)
        #else
        throw changed
        #endif
    }
    static func openChecked(_ url: URL, expected: Self? = nil) throws -> (FileHandle, Self) {
        #if canImport(Darwin)
        let fd = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
        guard fd >= 0 else { throw changed }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do {
            let identity = try descriptor(handle)
            guard identity == (try capture(url)), expected == nil || identity == expected else { throw changed }
            return (handle, identity)
        } catch { try? handle.close(); throw error }
        #else
        throw changed
        #endif
    }
    static func descriptor(_ handle: FileHandle) throws -> Self {
        #if canImport(Darwin)
        var value = stat()
        guard fstat(handle.fileDescriptor, &value) == 0 else { throw changed }
        return try Self(value)
        #else
        throw changed
        #endif
    }
}

// Owner lock survives staging and mapped native context. Only inactive marked directories may be reclaimed.
final class SandruneExplicitLease: @unchecked Sendable {
    let directory: URL
    private let lockHandle: FileHandle
    private static let marker = Data("sandrune-explicit-v1\n".utf8)
    private static let namePattern = "^sandrune-explicit-[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"
    private static let allowed: Set<String> = ["lease", "owner", "selected.gguf", "selected.keng"]
    private init(directory: URL, handle: FileHandle) { self.directory = directory; lockHandle = handle }
    static func create(in root: URL) throws -> SandruneExplicitLease {
        #if canImport(Darwin)
        let fm = FileManager.default
        let dir = root.appendingPathComponent("sandrune-explicit-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        do {
            let lockURL = dir.appendingPathComponent("lease")
            let fd = Darwin.open(lockURL.path, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard fd >= 0 else { throw SandruneFileIdentity.changed }
            let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
            guard flock(fd, LOCK_EX | LOCK_NB) == 0 else { try? handle.close(); throw SandruneFileIdentity.changed }
            // Publication marker is created only while the ownership lock is held.
            try marker.write(to: dir.appendingPathComponent("owner"), options: .withoutOverwriting)
            return SandruneExplicitLease(directory: dir, handle: handle)
        } catch { try? fm.removeItem(at: dir); throw error }
        #else
        throw SandruneFileIdentity.changed
        #endif
    }
    func remove() { try? FileManager.default.removeItem(at: directory); try? lockHandle.close() }
    static func scavenge(in root: URL) {
        #if canImport(Darwin)
        let fm = FileManager.default
        for dir in (try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey])) ?? [] {
            guard dir.lastPathComponent.range(of: namePattern, options: .regularExpression) != nil,
                  let attrs = try? dir.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]), attrs.isDirectory == true, attrs.isSymbolicLink == false,
                  let children = try? fm.contentsOfDirectory(atPath: dir.path), Set(children).isSubset(of: allowed),
                  children.contains("lease"), children.contains("owner"), children.allSatisfy({ name in
                    guard let child = try? dir.appendingPathComponent(name).resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey]) else { return false }
                    return child.isRegularFile == true && child.isSymbolicLink == false
                  }) else { continue }
            let owner = dir.appendingPathComponent("owner")
            guard let ownerInfo = try? owner.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]), ownerInfo.isRegularFile == true, ownerInfo.isSymbolicLink == false, ownerInfo.fileSize == marker.count,
                  (try? Data(contentsOf: owner)) == marker else { continue }
            let lockURL = dir.appendingPathComponent("lease")
            let fd = Darwin.open(lockURL.path, O_RDWR | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
            if fd < 0 { continue }
            defer { _ = Darwin.close(fd) }
            var value = stat()
            guard fstat(fd, &value) == 0, (value.st_mode & S_IFMT) == S_IFREG, flock(fd, LOCK_EX | LOCK_NB) == 0 else { continue }
            // Lease free: no staging or native context owns this exact directory.
            try? fm.removeItem(at: dir)
        }
        #endif
    }
}

struct SandruneExplicitFiles: Sendable {
    let lease: SandruneExplicitLease, model: URL, engram: URL
    var directory: URL { lease.directory }
    let modelIdentity: SandruneFileIdentity, engramIdentity: SandruneFileIdentity
    static let reserve: UInt64 = 256 * 1024 * 1024

    static func stage(model: URL, expected: SandruneFileIdentity, sidecar: URL) throws -> Self {
        // llama_split_prefix requires the canonical -00001-of-000NN.gguf filename. A
        // single-file immutable snapshot cannot represent the entire shard set.
        guard model.lastPathComponent.range(of: "-[0-9]{5}-of-[0-9]{5}\\.gguf$", options: [.regularExpression, .caseInsensitive]) == nil else {
            throw SandruneModelImportError.stagingFailed("Explicit KENG loading requires a single-file GGUF, not a split shard.")
        }
        let scoped = sidecar.startAccessingSecurityScopedResource()
        defer { if scoped { sidecar.stopAccessingSecurityScopedResource() } }
        let (sourceModel, modelID) = try SandruneFileIdentity.openChecked(model, expected: expected)
        defer { try? sourceModel.close() }
        let (sourceEngram, engramID) = try SandruneFileIdentity.openChecked(sidecar)
        defer { try? sourceEngram.close() }
        let fm = FileManager.default
        let root = fm.temporaryDirectory
        SandruneExplicitLease.scavenge(in: root)
        let available = (try fm.attributesOfFileSystem(forPath: root.path)[.systemFreeSize] as? NSNumber)?.uint64Value ?? 0
        guard available >= reserve, modelID.size <= available - reserve, engramID.size <= available - reserve - modelID.size else {
            throw SandruneModelImportError.stagingFailed("Not enough private storage for an explicit model and KENG snapshot (256 MiB reserve).")
        }
        let lease = try SandruneExplicitLease.create(in: root)
        let dir = lease.directory
        do {
            let modelURL = dir.appendingPathComponent("selected.gguf"), engramURL = dir.appendingPathComponent("selected.keng")
            try copyChecked(sourceModel, identity: modelID, magic: Data([0x47,0x47,0x55,0x46]), to: modelURL)
            try copyChecked(sourceEngram, identity: engramID, magic: Data([0x4b,0x45,0x4e,0x47]), to: engramURL)
            guard try SandruneFileIdentity.capture(model) == expected else { throw SandruneFileIdentity.changed }
            return Self(lease: lease, model: modelURL, engram: engramURL, modelIdentity: try .capture(modelURL), engramIdentity: try .capture(engramURL))
        } catch { lease.remove(); throw error }
    }
    // Both the magic and every copied byte are read from the same checked descriptor.
    static func copyChecked(_ source: FileHandle, identity: SandruneFileIdentity, magic: Data, to dest: URL) throws {
        let fm = FileManager.default
        guard try source.read(upToCount: 4) == magic else { throw SandruneFileIdentity.changed }
        guard fm.createFile(atPath: dest.path, contents: nil, attributes: [.posixPermissions: 0o600]) else { throw SandruneFileIdentity.changed }
        do {
            let target = try FileHandle(forWritingTo: dest); defer { try? target.close() }
            try target.write(contentsOf: magic)
            var total: UInt64 = 4
            while let bytes = try source.read(upToCount: 65536), !bytes.isEmpty {
                try Task.checkCancellation()
                guard UInt64(bytes.count) <= identity.size - total else { throw SandruneFileIdentity.changed }
                try target.write(contentsOf: bytes); total += UInt64(bytes.count)
            }
            guard total == identity.size, try SandruneFileIdentity.descriptor(source) == identity else { throw SandruneFileIdentity.changed }
            try target.synchronize()
            try fm.setAttributes([.posixPermissions: 0o400], ofItemAtPath: dest.path)
        } catch { try? fm.removeItem(at: dest); throw error }
    }
    func verify() throws {
        guard try SandruneFileIdentity.capture(model) == modelIdentity, try SandruneFileIdentity.capture(engram) == engramIdentity else { throw SandruneFileIdentity.changed }
    }
    func remove() { lease.remove() }
}

/// Primary mobile navigation tabs for SandRunes iOS.
public enum SandruneMobileTab: String, CaseIterable, Identifiable, Sendable {
    case chat, silicon, models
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
    case nonFileURL, invalidGGUFMagic
    case invalidFilename(String), invalidExtension(String), unreadableFile(String), stagingFailed(String)

    public var errorDescription: String? {
        switch self {
        case .nonFileURL: return "Only local file URLs can be imported."
        case .invalidFilename(let r): return "Rejected unsafe model filename: \(r)"
        case .invalidExtension(let n): return "Unsupported model file '\(n)'. Select a .gguf file."
        case .unreadableFile(let r): return "Unable to read selected GGUF file: \(r)"
        case .invalidGGUFMagic: return "Invalid GGUF file: missing GGUF magic header."
        case .stagingFailed(let r): return "Failed to stage imported GGUF model: \(r)"
        }
    }
}

private func validateBaseFilename(_ raw: String, ext: String, invalidExtError: (String) -> SandruneModelImportError) throws -> String {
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
    guard trimmed.lowercased().hasSuffix(ext) else { throw invalidExtError(trimmed) }
    return trimmed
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

    public init(id: String, name: String, parameterScale: String, quantFormat: String, sizeGiB: Double, fileURL: URL? = nil, engramURL: URL? = nil) {
        self.id = id
        self.name = name
        self.parameterScale = parameterScale
        self.quantFormat = quantFormat
        self.sizeGiB = sizeGiB
        self.fileURL = fileURL
        self.engramURL = engramURL
    }

    public var estimatedBytes: UInt64 { UInt64(max(0.0, sizeGiB) * gibFactor) }
    public static func validateGGUFMagic(_ data: Data) -> Bool { data.count >= 4 && data.prefix(4).elementsEqual(ggufMagicBytes) }

    public static func sanitizeImportedFilename(_ raw: String) throws -> String {
        let trimmed = try validateBaseFilename(raw, ext: ".gguf") { .invalidExtension($0) }
        let rawStem = String(trimmed.dropLast(5))
        guard !rawStem.isEmpty else { throw SandruneModelImportError.invalidFilename("filename stem is empty.") }
        let mapped: [Character] = rawStem.unicodeScalars.map { s in
            let v = s.value
            let ok = (0x30...0x39).contains(v) || (0x41...0x5A).contains(v) || (0x61...0x7A).contains(v) || v == 0x2E || v == 0x5F || v == 0x2D
            return ok ? Character(s) : "_"
        }
        let cleanStem = String(mapped).trimmingCharacters(in: CharacterSet(charactersIn: "._"))
        guard !cleanStem.isEmpty, !cleanStem.contains("..") else { throw SandruneModelImportError.invalidFilename("sanitized filename stem is invalid.") }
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
        try fileManager.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            .appendingPathComponent("SandRunes", isDirectory: true).appendingPathComponent("Models", isDirectory: true)
    }

    public static func userDocumentsDirectory(fileManager: FileManager = .default) -> URL? {
        do { return try fileManager.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: false) }
        catch {
            NSLog("[SandRunes] documents directory resolution failed (code=%ld)", (error as NSError).code)
            return nil
        }
    }

    /// Compatibility API: KENG v1 has no trusted target checkpoint binding.
    @available(*, deprecated, message: "Select a trusted model-specific sidecar explicitly; no sibling inference.")
    public static func resolveSiblingEngram(for modelURL: URL, fileManager: FileManager = .default) -> URL? {
        nil
    }

    public static func stageImportedModel(from sourceURL: URL, sanitizedFilename: String, destinationDirectory: URL? = nil, fileManager: FileManager = .default) throws -> URL {
        let verifiedName = try sanitizeImportedFilename(sanitizedFilename)
        let modelsDir = try destinationDirectory ?? defaultModelsDirectory(fileManager: fileManager)
        try fileManager.createDirectory(at: modelsDir, withIntermediateDirectories: true)
        let destURL = modelsDir.appendingPathComponent(verifiedName, isDirectory: false)
        let dirPath = modelsDir.standardizedFileURL.path
        guard destURL.standardizedFileURL.path.hasPrefix(dirPath.hasSuffix("/") ? dirPath : dirPath + "/") else {
            throw SandruneModelImportError.invalidFilename("resolved path escapes models directory.")
        }
        let resolvedSource = sourceURL.resolvingSymlinksInPath()
        guard (try? resolvedSource.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true else {
            throw SandruneModelImportError.stagingFailed("selected item is not a regular file.")
        }
        if resolvedSource.standardizedFileURL == destURL.standardizedFileURL { return destURL }
        let tempURL = modelsDir.appendingPathComponent(".\(verifiedName).\(UUID().uuidString).tmp", isDirectory: false)
        do {
            let srcHandle = try FileHandle(forReadingFrom: resolvedSource)
            defer { try? srcHandle.close() }
            let header = try srcHandle.read(upToCount: 4) ?? Data()
            guard validateGGUFMagic(header) else { throw SandruneModelImportError.invalidGGUFMagic }
            guard fileManager.createFile(atPath: tempURL.path, contents: nil) else {
                throw SandruneModelImportError.stagingFailed("unable to create temporary staging file.")
            }
            let dstHandle = try FileHandle(forWritingTo: tempURL)
            do {
                try dstHandle.write(contentsOf: header)
                while let chunk = try srcHandle.read(upToCount: 65536), !chunk.isEmpty { try dstHandle.write(contentsOf: chunk) }
                try dstHandle.synchronize()
                try dstHandle.close()
            } catch {
                try? dstHandle.close()
                throw error
            }
            if fileManager.fileExists(atPath: destURL.path) { _ = try fileManager.replaceItemAt(destURL, withItemAt: tempURL) }
            else { try fileManager.moveItem(at: tempURL, to: destURL) }
            return destURL
        } catch let importErr as SandruneModelImportError {
            try? fileManager.removeItem(at: tempURL)
            throw importErr
        } catch {
            try? fileManager.removeItem(at: tempURL)
            throw SandruneModelImportError.stagingFailed(error.localizedDescription)
        }
    }

    public static func discoverStagedModels(in directory: URL? = nil, fileManager: FileManager = .default) -> [SandruneModelItem] {
        var directories: [URL] = []
        if let customDir = directory {
            directories.append(customDir)
        } else {
            if let defaultDir = try? defaultModelsDirectory(fileManager: fileManager) { directories.append(defaultDir) }
            if let docsDir = userDocumentsDirectory(fileManager: fileManager) {
                directories.append(docsDir)
                let docsModels = docsDir.appendingPathComponent("Models", isDirectory: true)
                if fileManager.fileExists(atPath: docsModels.path) { directories.append(docsModels) }
            }
        }
        var discovered: [SandruneModelItem] = []
        var seenPaths = Set<String>(), seenIDs = Set<String>()
        for dir in directories {
            let entries: [URL]
            do { entries = try fileManager.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey], options: [.skipsHiddenFiles]) }
            catch {
                NSLog("[SandRunes] model directory scan failed (code=%ld)", (error as NSError).code)
                continue
            }
            for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                let vals = try? entry.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
                guard vals?.isRegularFile == true, vals?.isSymbolicLink != true,
                      let cleanName = try? sanitizeImportedFilename(entry.lastPathComponent),
                      seenPaths.insert(entry.resolvingSymlinksInPath().standardizedFileURL.path).inserted,
                      let header = try? readGGUFMagicHeader(from: entry), validateGGUFMagic(header) else { continue }
                let item = importedItem(from: entry, sanitizedFilename: cleanName, fileManager: fileManager)
                if seenIDs.insert(item.id).inserted { discovered.append(item) }
            }
        }
        return discovered
    }

    public static func importedItem(from stagedURL: URL, sanitizedFilename: String, fileManager: FileManager = .default) -> SandruneModelItem {
        let stem = sanitizedFilename.lowercased().hasSuffix(".gguf") ? String(sanitizedFilename.dropLast(5)) : sanitizedFilename
        let byteCount = (try? fileManager.attributesOfItem(atPath: stagedURL.path)[.size] as? NSNumber)?.uint64Value ?? 0
        return SandruneModelItem(id: "local-\(sanitizedFilename.lowercased())", name: stem, parameterScale: "Local", quantFormat: "GGUF", sizeGiB: Double(byteCount) / gibFactor, fileURL: stagedURL, engramURL: nil)
    }

    public static let sampleCatalog: [SandruneModelItem] = [
        SandruneModelItem(id: "qwen3-4b-q4_k", name: "Qwen3", parameterScale: "4B", quantFormat: "Q4_K", sizeGiB: 2.3),
        SandruneModelItem(id: "bonsai-27b-q1_0", name: "Bonsai", parameterScale: "27B", quantFormat: "Q1_0", sizeGiB: 3.5),
        SandruneModelItem(id: "qwen4-35b-a3b-q3_k", name: "Qwen4", parameterScale: "35B-A3B", quantFormat: "Q3_K", sizeGiB: 15.0)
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
    public let modelName: String, quantFormat: String
    public let weightsGiB: Double, kvGiB: Double, scratchGiB: Double, totalGiB: Double, safeBudgetGiB: Double
    public let verdict: SandruneZeroSwapVerdict
    public var fitsZeroSwap: Bool { verdict == .fitsInVramZeroSwap || verdict == .fitsHybridZeroSwap }
}

public struct SandruneFleetPlanSummary: Equatable, Sendable {
    public let executionMode: String, placementSummary: String
    public let tensorParallelAllowed: Bool, isDemoCluster: Bool
    public let peerCount: Int
    public let weightsGiB: Double
}

public struct SandruneFailoverDrillSummary: Equatable, Sendable {
    public let outcome: String, droppedPeerName: String, modeBefore: String, modeAfter: String, fsmTrail: String
    public let recoveryMs: Double
    public let duplicateReplies: Int
}

public struct SandruneChatMessage: Identifiable, Equatable, Sendable {
    public enum Role: String, Equatable, Sendable { case user, assistant, system }
    public let id: UUID
    public let role: Role
    public let content: String
    public let tokensPerSecond: Double?
    public let sourceLabel: String?
    public let timestamp: Date

    public init(id: UUID = UUID(), role: Role, content: String, tokensPerSecond: Double? = nil, sourceLabel: String? = nil, timestamp: Date = Date()) {
        self.id = id
        self.role = role
        self.content = content
        self.tokensPerSecond = tokensPerSecond
        self.sourceLabel = sourceLabel
        self.timestamp = timestamp
    }
}

public struct SiliconKernelRecord: Identifiable, Equatable, Sendable {
    public let id: String, kernelName: String
    public let bandwidthGBs: Double?, roofPercent: Double?, dramReferenceGBs: Double?
    public let isSLCCacheAssisted: Bool

    public init(id: String, kernelName: String, bandwidthGBs: Double?, roofPercent: Double?, dramReferenceGBs: Double? = nil, isSLCCacheAssisted: Bool = false) {
        self.id = id
        self.kernelName = kernelName
        self.bandwidthGBs = bandwidthGBs
        self.roofPercent = roofPercent
        self.dramReferenceGBs = dramReferenceGBs
        self.isSLCCacheAssisted = isSLCCacheAssisted
    }

    public static let defaultAppleMetalRecords: [SiliconKernelRecord] = [
        SiliconKernelRecord(id: "metal-f16", kernelName: "f16", bandwidthGBs: 84.6, roofPercent: 99.7, dramReferenceGBs: 84.9, isSLCCacheAssisted: false),
        SiliconKernelRecord(id: "metal-q4_0-slc", kernelName: "q4_0", bandwidthGBs: 110.3, roofPercent: nil, dramReferenceGBs: 106.5, isSLCCacheAssisted: true),
        SiliconKernelRecord(id: "metal-q8_0", kernelName: "q8_0", bandwidthGBs: 84.4, roofPercent: 99.4, dramReferenceGBs: 84.9, isSLCCacheAssisted: false)
    ]
}

#if canImport(SwiftUI)
@MainActor
public final class SandruneMobileViewModel: ObservableObject {
    @Published public var selectedTab: SandruneMobileTab = .silicon
    @Published public var appearance: SilicaAppearance = .system
    @Published public var deviceName: String
    @Published public var kernelRecords: [SiliconKernelRecord]
    @Published public var selectedKernelIndex = 0
    @Published public var thermalLevel: SandruneThermalLevel = SandruneThermalLevel.current
    @Published public var models: [SandruneModelItem]
    @Published public var selectedModelID: String?
    @Published public var loadedModelID: String?
    @Published public var isLoadingModel = false
    @Published public var isGenerating = false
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
    @Published public var useCustomRemoteSampling = false
    @Published public var promptDraft = ""
    @Published public var messages: [SandruneChatMessage] = []
    @Published public var meshPeers: [SandruneMeshPeer] = []
    @Published public var selectedMeshPeerID: String?
    @Published public var isRefreshingMesh = false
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

    public init(engine: SandruneEngine = SandruneEngine(), remoteClient: SandruneRemoteChatClient = SandruneRemoteChatClient(), deviceName: String = "Apple Silicon Metal", models: [SandruneModelItem] = SandruneModelItem.sampleCatalog, kernelRecords: [SiliconKernelRecord] = SiliconKernelRecord.defaultAppleMetalRecords, modelsDirectory: URL? = nil, importCopyHandler: ModelImportCopyHandler? = nil) {
        self.engine = engine
        self.remoteClient = remoteClient
        self.deviceName = deviceName
        self.models = models
        self.selectedModelID = models.first?.id
        self.kernelRecords = kernelRecords
        self.modelsDirectoryOverride = modelsDirectory
        self.importCopyHandler = importCopyHandler ?? { src, name in
            try SandruneModelItem.stageImportedModel(from: src, sanitizedFilename: name, destinationDirectory: modelsDirectory)
        }
        loadSavedMeshPeers()
        Task.detached(priority: .utility) { SandruneExplicitLease.scavenge(in: FileManager.default.temporaryDirectory) }
    }

    public func loadPersistedModels() async {
        let dir = modelsDirectoryOverride
        let discovered = await Task.detached(priority: .utility) { SandruneModelItem.discoverStagedModels(in: dir) }.value
        let discoveredIDs = Set(discovered.map { $0.id })
        models.removeAll { $0.id.hasPrefix("local-") && $0.id != loadedModelID && !discoveredIDs.contains($0.id) }
        for item in discovered.reversed() {
            if let idx = models.firstIndex(where: { $0.id == item.id }) { models[idx] = item } else { models.insert(item, at: 0) }
        }
        if selectedModelID == nil || selectedModel?.fileURL == nil { selectedModelID = discovered.first?.id }
    }

    public func refreshModels() async {
        await loadPersistedModels()
        await refreshTelemetry()
    }

    public var activeKernelRecord: SiliconKernelRecord {
        guard !kernelRecords.isEmpty else { return SiliconKernelRecord(id: "fallback", kernelName: "f16", bandwidthGBs: nil, roofPercent: nil) }
        return kernelRecords[max(0, min(selectedKernelIndex, kernelRecords.count - 1))]
    }

    public var roofMetrics: SiliconRoofMetrics {
        let rec = activeKernelRecord
        return SiliconRoofMetrics(deviceName: deviceName, kernelName: rec.kernelName, backendLabel: "Metal", roofPercent: rec.roofPercent, bandwidthGBs: rec.bandwidthGBs, dramReferenceGBs: rec.dramReferenceGBs, tokensPerSecond: lastTokensPerSecond, isSLCCacheAssisted: rec.isSLCCacheAssisted, thermalLevel: thermalLevel)
    }

    public var selectedModel: SandruneModelItem? { models.first(where: { $0.id == selectedModelID }) ?? models.first }
    public var loadedModel: SandruneModelItem? { models.first(where: { $0.id == loadedModelID }) }
    public var chatEligibleMeshPeers: [SandruneMeshPeer] { meshPeers.filter { $0.role != .clientOnly } }
    public var selectedMeshPeer: SandruneMeshPeer? { selectedMeshPeerID.flatMap { pid in chatEligibleMeshPeers.first { $0.id == pid } } }
    public var hasActiveInferenceTarget: Bool { selectedMeshPeer != nil || loadedModel != nil }

    public var activeTargetLabel: String {
        if let peer = selectedMeshPeer {
            return "Fleet \u{00B7} \(peer.name) \u{00B7} \(peer.activeModel.isEmpty ? peer.transport.badgeText : peer.activeModel)"
        }
        if let model = loadedModel { return "\(model.name) \(model.parameterScale) \u{00B7} \(model.quantFormat)" }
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
        guard !isGenerating, selectedMeshPeerID != id else { return }
        selectedMeshPeerID = id
        clearHistory()
        statusError = nil
        SilicaHaptics.selectionChanged()
    }

    @discardableResult
    public func addManualMeshPeer(address: String, name: String? = nil, token: String? = nil) throws -> SandruneMeshPeer {
        let ep = try SandruneMeshValidator.parseEndpoint(address)
        let trimmedName = (name ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let peer = SandruneMeshPeer(name: trimmedName.isEmpty ? ep.host : trimmedName, host: ep.host, port: ep.port, scheme: ep.scheme, transport: ep.transport, isOnline: false, isSaved: true)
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
        guard let comps = URLComponents(string: uriString.trimmingCharacters(in: .whitespacesAndNewlines)),
              comps.scheme?.lowercased() == "sandrunes", comps.host?.lowercased() == "pair" else {
            throw SandruneModelImportError.invalidFilename("Expected sandrunes://pair?host=...&port=... URI")
        }
        let params = Dictionary(uniqueKeysWithValues: (comps.queryItems ?? []).map { ($0.name.lowercased(), $0.value ?? "") })
        let host = (params["host"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let port = (params["port"] ?? "8080").trimmingCharacters(in: .whitespacesAndNewlines)
        let role = (params["role"] ?? "chat").lowercased()
        guard role == "chat" || role == "admin" else { throw SandruneModelImportError.invalidFilename("Pairing role must be chat or admin") }
        return try addManualMeshPeer(address: "\((params["scheme"] ?? "http").lowercased())://\(host):\(port)", name: params["name"], token: params["token"])
    }

    public func removeMeshPeer(id: String) {
        meshPeers.removeAll { $0.id == id }
        meshPeerTokens.removeValue(forKey: id)
        deletePeerTokenFromKeychain(peerID: id)
        if selectedMeshPeerID == id { selectedMeshPeerID = nil }
        persistSavedMeshPeers()
    }

    #if canImport(Security)
    private func keychainQuery(peerID: String) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: Self.keychainService, kSecAttrAccount as String: peerID]
    }
    #endif

    private func savePeerTokenToKeychain(peerID: String, token: String) {
        #if canImport(Security)
        guard let data = token.data(using: .utf8) else { return }
        let query = keychainQuery(peerID: peerID)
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
        var query = keychainQuery(peerID: peerID)
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var result: AnyObject?
        if SecItemCopyMatching(query as CFDictionary, &result) == errSecSuccess,
           let data = result as? Data, let tok = String(data: data, encoding: .utf8), !tok.isEmpty { return tok }
        #endif
        return nil
    }

    private func deletePeerTokenFromKeychain(peerID: String) {
        #if canImport(Security)
        SecItemDelete(keychainQuery(peerID: peerID) as CFDictionary)
        #endif
    }

    public static func sanitizeImportedEngramFilename(_ raw: String) throws -> String {
        try validateBaseFilename(raw, ext: ".keng") { _ in .invalidFilename("expected a .keng engram file.") }
    }

    @discardableResult
    public func importLocalEngram(from url: URL) async -> URL? {
        guard !isLoadingModel, !isGenerating else { return nil }
        statusError = nil
        do {
            guard url.isFileURL else { throw SandruneModelImportError.nonFileURL }
            _ = try Self.sanitizeImportedEngramFilename(url.lastPathComponent)
            let destDir = try modelsDirectoryOverride ?? SandruneModelItem.defaultModelsDirectory()
            try FileManager.default.createDirectory(at: destDir, withIntermediateDirectories: true)
            let destURL = destDir.appendingPathComponent("engram-\(UUID().uuidString).keng", isDirectory: false)
            let didAccess = url.startAccessingSecurityScopedResource()
            defer { if didAccess { url.stopAccessingSecurityScopedResource() } }
            let (handle, identity) = try SandruneFileIdentity.openChecked(url)
            defer { try? handle.close() }
            let available = (try FileManager.default.attributesOfFileSystem(forPath: destDir.path)[.systemFreeSize] as? NSNumber)?.uint64Value ?? 0
            guard available >= SandruneExplicitFiles.reserve, identity.size <= available - SandruneExplicitFiles.reserve else { throw SandruneFileIdentity.changed }
            try SandruneExplicitFiles.copyChecked(handle, identity: identity, magic: Data([0x4b,0x45,0x4e,0x47]), to: destURL)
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
            if selectedModelID == item.id { selectedModelID = models.first?.id }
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
        var probed: [SandruneMeshPeer] = []
        for peer in meshPeers { probed.append(await remoteClient.probe(peer: peer, token: meshPeerTokens[peer.id])) }
        probed.forEach { upsertDiscoveredPeer($0) }
    }

    private func probeSinglePeer(id: String) async {
        guard let peer = meshPeers.first(where: { $0.id == id }) else { return }
        upsertDiscoveredPeer(await remoteClient.probe(peer: peer, token: meshPeerTokens[id]))
    }

    public func upsertDiscoveredPeer(_ peer: SandruneMeshPeer) {
        if let idx = meshPeers.firstIndex(where: { $0.id == peer.id }) {
            var e = meshPeers[idx]
            if (!peer.name.isEmpty && e.name == e.host) || peer.isSaved { e.name = peer.name }
            if !peer.gpu.isEmpty { e.gpu = peer.gpu }
            if !peer.models.isEmpty { e.models = peer.models }
            if !peer.activeModel.isEmpty { e.activeModel = peer.activeModel }
            e.modelProbeError = peer.modelProbeError
            e.latencyMs = peer.latencyMs ?? e.latencyMs
            e.isOnline = peer.isOnline
            e.authRequired = peer.authRequired || e.authRequired
            e.isSaved = e.isSaved || peer.isSaved
            if e.pinnedIP == nil { e.pinnedIP = peer.pinnedIP }
            if let beaconPort = peer.beaconPort {
                e.beaconPort = beaconPort
                e.role = peer.role
                e.sandruneInstalled = peer.sandruneInstalled
                e.thermalC = peer.thermalC
                e.rpcActive = peer.rpcActive
                e.rdmaCapable = peer.rdmaCapable
            }
            meshPeers[idx] = e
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
        do { decoded = try JSONDecoder().decode([SandruneMeshPeer].self, from: data) }
        catch {
            NSLog("[SandRunes] failed to decode saved mesh peers (code=%ld)", (error as NSError).code)
            return
        }
        for var p in decoded where (p.scheme == "http" || p.scheme == "https") && (1...65535).contains(p.port) && (try? SandruneMeshValidator.classifyHost(p.host)) != nil {
            if let pin = p.pinnedIP, (try? SandruneMeshValidator.classifyHost(pin)) == nil { p.pinnedIP = nil }
            p.isSaved = true
            p.isOnline = false
            if let savedTok = loadPeerTokenFromKeychain(peerID: p.id) { meshPeerTokens[p.id] = savedTok }
            upsertDiscoveredPeer(p)
        }
    }

    private func persistSavedMeshPeers() {
        do { UserDefaults.standard.set(try JSONEncoder().encode(meshPeers.filter { $0.isSaved }), forKey: Self.savedPeersDefaultsKey) }
        catch {
            NSLog("[SandRunes] failed to persist saved mesh peers (code=%ld)", (error as NSError).code)
        }
    }

    public func refreshTelemetry() async {
        thermalLevel = SandruneThermalLevel.current
        availableBytes = await engine.availableMemoryBytes()
        guard let model = selectedModel else { return }
        if let url = model.fileURL {
            do {
                lastMemoryBudget = try await engine.memoryBudget(forModelAt: url, contextSize: contextSize, kvBytesPerToken: kvBytesPerToken)
                return
            } catch {
                NSLog("[SandRunes] live memoryBudget probe failed (code=%ld)", (error as NSError).code)
            }
        }
        let phys = ProcessInfo.processInfo.physicalMemory
        let fallbackAvailable = availableBytes > 0 ? availableBytes : (phys / 10) * 6
        lastMemoryBudget = SandruneMemoryBudget.evaluate(modelBytes: model.estimatedBytes, contextSize: contextSize, kvBytesPerToken: kvBytesPerToken, physicalMemoryBytes: phys, jetsamAvailableBytes: fallbackAvailable, metalRecommendedMaxWorkingSetBytes: fallbackAvailable)
    }

    public func selectKernel(index: Int) {
        guard (0..<kernelRecords.count).contains(index) else { return }
        selectedKernelIndex = index
        SilicaHaptics.selectionChanged()
    }

    @discardableResult
    public func importLocalModel(from url: URL) async -> SandruneModelItem? {
        guard !isLoadingModel, !isGenerating else { return nil }
        statusError = nil
        do {
            guard url.isFileURL else { throw SandruneModelImportError.nonFileURL }
            if url.pathComponents.contains("..") { throw SandruneModelImportError.invalidFilename("path traversal is not allowed.") }
            let sanitizedFilename = try SandruneModelItem.sanitizeImportedFilename(url.lastPathComponent)
            if loadedModelID == "local-\(sanitizedFilename.lowercased())" {
                throw SandruneModelImportError.stagingFailed("Unload \(sanitizedFilename) before replacing its GGUF file.")
            }
            isLoadingModel = true
            defer { isLoadingModel = false }
            let copyHandler = importCopyHandler
            let item = try await Task.detached(priority: .userInitiated) {
                let didAccess = url.startAccessingSecurityScopedResource()
                defer { if didAccess { url.stopAccessingSecurityScopedResource() } }
                let header = try SandruneModelItem.readGGUFMagicHeader(from: url)
                guard SandruneModelItem.validateGGUFMagic(header) else { throw SandruneModelImportError.invalidGGUFMagic }
                return SandruneModelItem.importedItem(from: try copyHandler(url, sanitizedFilename), sanitizedFilename: sanitizedFilename)
            }.value
            if let idx = models.firstIndex(where: { $0.id == item.id }) { models[idx] = item } else { models.insert(item, at: 0) }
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
        if let engramURL {
            guard let url = item.fileURL, let identity = try? SandruneFileIdentity.capture(url) else { statusError = SandruneFileIdentity.changed.localizedDescription; return }
            await loadExplicitModel(item, expected: identity, sidecar: engramURL)
            return
        }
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
            lastMemoryBudget = try await engine.load(modelURL: url, contextSize: contextSize, engramURL: nil, kvBytesPerToken: kvBytesPerToken)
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

    func loadExplicitModel(_ item: SandruneModelItem, expected: SandruneFileIdentity, sidecar: URL) async {
        guard !isGenerating, !isLoadingModel, loadedModelID == nil, selectedModelID == item.id, selectedModel?.fileURL == item.fileURL, let url = item.fileURL else {
            statusError = "Model selection changed. Select and load with .keng again."; return
        }
        statusError = nil; isLoadingModel = true
        defer { isLoadingModel = false }
        var staged: SandruneExplicitFiles?
        do {
            let task = Task.detached(priority: .userInitiated) { try SandruneExplicitFiles.stage(model: url, expected: expected, sidecar: sidecar) }
            let files = try await withTaskCancellationHandler(operation: { try await task.value }, onCancel: { task.cancel() })
            staged = files
            try Task.checkCancellation()
            guard selectedModelID == item.id, selectedModel?.fileURL == url, loadedModelID == nil, try SandruneFileIdentity.capture(url) == expected else { throw SandruneFileIdentity.changed }
            try files.verify()
            staged = nil // engine actor owns the lease, including failure/cancellation cleanup.
            lastMemoryBudget = try await engine.loadExplicit(files, originalURL: url, expected: expected, contextSize: contextSize, kvBytesPerToken: kvBytesPerToken)
            if Task.isCancelled { await engine.unloadExplicit(files); throw CancellationError() }
            clearHistory(); loadedModelID = item.id; thermalLevel = SandruneThermalLevel.current; SilicaHaptics.notifySuccess()
        } catch {
            staged?.remove(); statusError = error.localizedDescription; SilicaHaptics.notifyWarning()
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
        if let pid = activePlaceholderID, let idx = messages.firstIndex(where: { $0.id == pid }) {
            let cur = messages[idx]
            messages[idx] = SandruneChatMessage(id: pid, role: .assistant, content: cur.content.isEmpty ? "[Generation stopped]" : cur.content + "\n[Generation stopped]", sourceLabel: cur.sourceLabel)
        }
        activePlaceholderID = nil
        thermalLevel = SandruneThermalLevel.current
        isGenerating = false
    }

    public func sendPrompt() async {
        let draft = promptDraft
        guard !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !isGenerating, !isLoadingModel else { return }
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
                        peer: peer, token: meshPeerTokens[peer.id], draft: draft, history: history, maxTokens: maxTokens,
                        temperature: useCustomRemoteSampling ? temperature : nil, topP: useCustomRemoteSampling ? topP : nil,
                        onToken: { [weak self] partial in
                            guard let self = self, let idx = self.messages.firstIndex(where: { $0.id == placeholderID }) else { return }
                            self.messages[idx] = SandruneChatMessage(id: placeholderID, role: .assistant, content: partial, sourceLabel: peer.name)
                        }
                    )
                    if Task.isCancelled { return }
                    lastReplyTiming = timing
                    lastTokensPerSecond = timing.tokensPerSecond
                    if let idx = messages.firstIndex(where: { $0.id == placeholderID }) {
                        messages[idx] = SandruneChatMessage(id: placeholderID, role: .assistant, content: output, tokensPerSecond: timing.tokensPerSecond, sourceLabel: peer.name)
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
                let (output, timing) = try await engine.generate(draft: draft, history: history, maxTokens: maxTokens, temperature: temperature, topP: topP)
                if Task.isCancelled { return }
                lastReplyTiming = timing
                lastTokensPerSecond = timing?.tokensPerSecond
                messages.append(SandruneChatMessage(role: .assistant, content: output, tokensPerSecond: timing?.tokensPerSecond))
                SilicaHaptics.lightImpact()
            }
        } catch is CancellationError {
            return
        } catch {
            if Task.isCancelled { return }
            messages.removeAll { $0.id == pending.id }
            promptDraft = promptDraft.isEmpty ? draft : (promptDraft == draft ? promptDraft : draft + "\n" + promptDraft)
            statusError = error.localizedDescription
            SilicaHaptics.notifyWarning()
        }
    }

    public var zeroSwapEnvelope: SandruneZeroSwapEnvelope {
        let model = selectedModel ?? models.first
        let weights = max(0.0, model?.sizeGiB ?? 0.0)
        let kvGiB = Double(contextSize) * Double(kvBytesPerToken) / gibFactor
        let totalGiB = weights + kvGiB + 0.40
        let rawLimit = Double(lastMemoryBudget?.effectiveLimitBytes ?? 0) / gibFactor
        let safeBudgetGiB = rawLimit > 0.25 ? rawLimit : max(2.0, Double(availableBytes) / gibFactor)
        let verdict: SandruneZeroSwapVerdict = totalGiB <= safeBudgetGiB ? .fitsInVramZeroSwap
            : (totalGiB <= safeBudgetGiB * 1.15 ? .rejectedSwapThrashRisk : .rejectedOomUnsafe)
        return SandruneZeroSwapEnvelope(modelName: model?.name ?? "None", quantFormat: model?.quantFormat ?? "GGUF", weightsGiB: weights, kvGiB: kvGiB, scratchGiB: 0.40, totalGiB: totalGiB, safeBudgetGiB: safeBudgetGiB, verdict: verdict)
    }

    public func evaluateFleetPlan(weightsGiB: Double? = nil) {
        let targetW = max(1.0, weightsGiB ?? selectedModel?.sizeGiB ?? 18.0)
        let onlinePeers = meshPeers.filter { $0.isOnline }
        let isDemo = onlinePeers.isEmpty
        let effectiveCount = isDemo ? 3 : max(1, onlinePeers.count + 1)
        let rawLimit = Double(lastMemoryBudget?.effectiveLimitBytes ?? 0) / gibFactor
        let mode = (targetW <= (rawLimit > 0.25 ? rawLimit : 6.0) || effectiveCount == 1) ? "route" : "split"
        let names = isDemo ? ["local-ios", "laptop-16g", "steam-deck-16g"] : ([deviceName] + onlinePeers.prefix(3).map { $0.name })
        let summary = mode == "route" ? "\(names[0]): full model (L0-31)" : "\(names[0]): L0-34 -> \(names[1]): L35-63"
        fleetPlan = SandruneFleetPlanSummary(executionMode: mode, placementSummary: summary, tensorParallelAllowed: false, isDemoCluster: isDemo, peerCount: effectiveCount, weightsGiB: targetW)
    }

    public func runFleetFailoverDrill(weightsGiB: Double? = nil) {
        if fleetPlan == nil { evaluateFleetPlan(weightsGiB: weightsGiB) }
        let onlinePeers = meshPeers.filter { $0.isOnline }
        let isDemo = onlinePeers.isEmpty
        let dropped = isDemo ? "laptop-16g" : (onlinePeers.first?.name ?? deviceName)
        let before = fleetPlan?.executionMode ?? "split"
        let survivors = isDemo ? 2 : max(0, onlinePeers.count)
        let recovered = survivors >= 1 && (before == "route" || (fleetPlan?.weightsGiB ?? 18.0) <= 12.0)
        let state = recovered ? "RECOVERED" : "UNRECOVERABLE_CAPACITY_LOSS"
        failoverDrill = SandruneFailoverDrillSummary(outcome: state, droppedPeerName: dropped, modeBefore: before, modeAfter: recovered ? "route" : "none", fsmTrail: "EXECUTING -> NODE_FAULT_DETECTED -> REPLANNING -> \(state)", recoveryMs: recovered ? 0.3 : 0.2, duplicateReplies: 0)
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
