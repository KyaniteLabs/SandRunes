import Foundation

#if canImport(Sandrune)
import Sandrune
#endif

public enum SandruneError: Error, Equatable, LocalizedError, Sendable {
    case invalidArgument(String), fileNotFound(URL), bufferTooSmall(requiredBytes: Int)
    case oomHeadroomExceeded(requiredBytes: UInt64, availableBytes: UInt64, safetyHeadroomBytes: UInt64)
    case modelLoadFailed(statusCode: Int32, message: String), contextInitFailed(statusCode: Int32, message: String)
    case tokenizeFailed(statusCode: Int32, message: String), decodeFailed(statusCode: Int32, message: String)
    case internalError(statusCode: Int32, message: String), coolingDown, modelNotLoaded, backendUnavailable

    public var errorDescription: String? {
        switch self {
        case .invalidArgument(let d): return "Invalid argument: \(d)"
        case .fileNotFound(let url): return "File not found: \(url.path)"
        case .oomHeadroomExceeded(let req, let avail, let hr):
            return "Insufficient iOS Jetsam memory headroom: required \(req) bytes (including \(hr) bytes headroom) exceeds available \(avail) bytes"
        case .modelLoadFailed(let c, let m): return "Model load failed (\(c)): \(m)"
        case .contextInitFailed(let c, let m): return "Context initialization failed (\(c)): \(m)"
        case .tokenizeFailed(let c, let m): return "Prompt tokenization failed (\(c)): \(m)"
        case .decodeFailed(let c, let m): return "Metal decode failed (\(c)): \(m)"
        case .bufferTooSmall(let req): return "Output buffer too small; required \(req) bytes"
        case .coolingDown: return "Device is cooling down. Wait for it to cool, then retry."
        case .modelNotLoaded: return "No GGUF model is currently loaded"
        case .backendUnavailable: return "Sandrune native XCFramework backend is unavailable on this platform"
        case .internalError(let c, let m): return "Sandrune internal error (\(c)): \(m)"
        }
    }
}

public struct SandruneMemoryBudget: Equatable, Sendable {
    public let physicalMemoryBytes: UInt64
    public let jetsamAvailableBytes: UInt64
    public let metalRecommendedMaxWorkingSetBytes: UInt64
    public let effectiveLimitBytes: UInt64
    public let safetyHeadroomBytes: UInt64
    public let estimatedKVCacheBytes: UInt64
    public let estimatedModelBytes: UInt64
    public let estimatedTotalBytes: UInt64
    public let fitsInBudget: Bool

    public init(physicalMemoryBytes: UInt64, jetsamAvailableBytes: UInt64, metalRecommendedMaxWorkingSetBytes: UInt64, effectiveLimitBytes: UInt64, safetyHeadroomBytes: UInt64, estimatedKVCacheBytes: UInt64, estimatedModelBytes: UInt64, estimatedTotalBytes: UInt64, fitsInBudget: Bool) {
        self.physicalMemoryBytes = physicalMemoryBytes
        self.jetsamAvailableBytes = jetsamAvailableBytes
        self.metalRecommendedMaxWorkingSetBytes = metalRecommendedMaxWorkingSetBytes
        self.effectiveLimitBytes = effectiveLimitBytes
        self.safetyHeadroomBytes = safetyHeadroomBytes
        self.estimatedKVCacheBytes = estimatedKVCacheBytes
        self.estimatedModelBytes = estimatedModelBytes
        self.estimatedTotalBytes = estimatedTotalBytes
        self.fitsInBudget = fitsInBudget
    }

    public static func evaluate(modelBytes: UInt64, contextSize: UInt32 = SandruneEngine.defaultContextSize, kvBytesPerToken: UInt64 = SandruneEngine.defaultKVBytesPerToken, safetyHeadroomBytes: UInt64 = SandruneEngine.defaultSafetyHeadroomBytes, physicalMemoryBytes: UInt64, jetsamAvailableBytes: UInt64, metalRecommendedMaxWorkingSetBytes: UInt64, jetsamQueried: Bool = false) -> SandruneMemoryBudget {
        let effContext = contextSize == 0 ? SandruneEngine.defaultContextSize : contextSize
        let effKV = kvBytesPerToken == 0 ? SandruneEngine.defaultKVBytesPerToken : kvBytesPerToken
        let effHeadroom = safetyHeadroomBytes == 0 ? SandruneEngine.defaultSafetyHeadroomBytes : safetyHeadroomBytes
        let limit: UInt64
        if jetsamQueried && jetsamAvailableBytes == 0 { limit = 0 }
        else if jetsamAvailableBytes > 0 && metalRecommendedMaxWorkingSetBytes > 0 { limit = min(jetsamAvailableBytes, metalRecommendedMaxWorkingSetBytes) }
        else if jetsamAvailableBytes > 0 { limit = jetsamAvailableBytes }
        else if metalRecommendedMaxWorkingSetBytes > 0 { limit = metalRecommendedMaxWorkingSetBytes }
        else { limit = (physicalMemoryBytes / 10) * 6 }
        let kv = UInt64(effContext).multipliedReportingOverflow(by: effKV)
        let estKV = kv.overflow ? UInt64.max : kv.partialValue
        let sub = modelBytes.addingReportingOverflow(estKV)
        let tot = (sub.overflow ? UInt64.max : sub.partialValue).addingReportingOverflow(effHeadroom)
        let estTotal = tot.overflow ? UInt64.max : tot.partialValue
        return SandruneMemoryBudget(physicalMemoryBytes: physicalMemoryBytes, jetsamAvailableBytes: jetsamAvailableBytes, metalRecommendedMaxWorkingSetBytes: metalRecommendedMaxWorkingSetBytes, effectiveLimitBytes: limit, safetyHeadroomBytes: effHeadroom, estimatedKVCacheBytes: estKV, estimatedModelBytes: modelBytes, estimatedTotalBytes: estTotal, fitsInBudget: limit > 0 && estTotal <= limit)
    }
}

public protocol SandruneNativeBackend: Sendable {
    func queryMemoryBudget(modelPath: String?, contextSize: UInt32, safetyHeadroomBytes: UInt64, kvBytesPerToken: UInt64) throws -> SandruneMemoryBudget
    func initializeContext(modelPath: String, engramPath: String?, contextSize: UInt32, safetyHeadroomBytes: UInt64, kvBytesPerToken: UInt64) throws -> (handle: OpaquePointer, budget: SandruneMemoryBudget)
    func generateText(handle: OpaquePointer, prompt: String, maxTokens: Int32, temperature: Float, topP: Float) throws -> String
    func freeContext(_ handle: OpaquePointer)
}

protocol ChatSessionBackend: SandruneNativeBackend {
    func usesLFMChat(_ handle: OpaquePointer) -> Bool
    func formatChat(_ handle: OpaquePointer, draft: String, history: [SandruneChatMessage]) -> String?
    func lastTuneSummary(_ handle: OpaquePointer) -> String?
    func resetHistory(_ handle: OpaquePointer)
    func lastTiming(_ handle: OpaquePointer) -> SandruneReplyTiming?
}

extension ChatSessionBackend {
    func formatChat(_ handle: OpaquePointer, draft: String, history: [SandruneChatMessage]) -> String? { nil }
    func lastTuneSummary(_ handle: OpaquePointer) -> String? { nil }
}

#if canImport(Sandrune)
private struct LiveSandruneBackend: ChatSessionBackend {
    func usesLFMChat(_ handle: OpaquePointer) -> Bool { sandrune_ios_lfm_chat(handle) != 0 }

    func lastTuneSummary(_ handle: OpaquePointer) -> String? {
        var buf = [CChar](repeating: 0, count: 256)
        return sandrune_ios_last_tune_summary(handle, &buf, buf.count) > 0 ? String(cString: buf) : nil
    }

    func formatChat(_ handle: OpaquePointer, draft: String, history: [SandruneChatMessage]) -> String? {
        let items = history.map { ($0.role.rawValue, $0.content) } + [("user", draft)]
        let cRoles = items.map { strdup($0.0) }
        let cBodies = items.map { strdup($0.1) }
        defer {
            cRoles.forEach { free($0) }
            cBodies.forEach { free($0) }
        }
        let cMsgs = zip(cRoles, cBodies).map { sandrune_ios_chat_message_t(role: $0, content: $1) }
        var capacity = max(4096, items.reduce(0) { $0 + $1.1.utf8.count } * 2 + 512)
        for _ in 0..<2 {
            var outBuf = [CChar](repeating: 0, count: capacity)
            var written = 0
            let status = cMsgs.withUnsafeBufferPointer { sandrune_ios_format_chat(handle, $0.baseAddress, $0.count, 1, &outBuf, capacity, &written) }
            if status == SANDRUNE_IOS_OK { return String(cString: outBuf) }
            if status == SANDRUNE_IOS_ERR_BUFFER_TOO_SMALL, written > capacity {
                capacity = written + 64
                continue
            }
            return nil
        }
        return nil
    }

    func resetHistory(_ handle: OpaquePointer) { sandrune_ios_reset_history(handle) }

    func lastTiming(_ handle: OpaquePointer) -> SandruneReplyTiming? {
        let t = sandrune_ios_last_timing(handle)
        guard t.count > 0 else { return nil }
        return SandruneReplyTiming(generatedTokens: Int(t.count), reusedTokens: Int(t.skipped), timeToFirstToken: t.first - t.start, decodeDuration: t.last - t.first)
    }

    private static func convertBudget(_ raw: sandrune_ios_memory_budget_t) -> SandruneMemoryBudget {
        SandruneMemoryBudget(
            physicalMemoryBytes: raw.physical_memory_bytes, jetsamAvailableBytes: raw.jetsam_available_bytes,
            metalRecommendedMaxWorkingSetBytes: raw.metal_recommended_max_working_set_bytes, effectiveLimitBytes: raw.effective_limit_bytes,
            safetyHeadroomBytes: raw.safety_headroom_bytes, estimatedKVCacheBytes: raw.estimated_kv_cache_bytes,
            estimatedModelBytes: raw.estimated_model_bytes, estimatedTotalBytes: raw.estimated_total_bytes, fitsInBudget: raw.fits_in_budget != 0
        )
    }

    private static func mapStatus(_ status: sandrune_ios_status_t, modelPath: String? = nil, engramPath: String? = nil, budget: SandruneMemoryBudget? = nil, requiredBytes: Int = 0) -> SandruneError {
        let msg = sandrune_ios_status_string(status).map { String(cString: $0) } ?? "status=\(status.rawValue)"
        switch status {
        case SANDRUNE_IOS_ERR_HEAT: return .coolingDown
        case SANDRUNE_IOS_ERR_INVALID_ARG: return .invalidArgument(msg)
        case SANDRUNE_IOS_ERR_FILE_NOT_FOUND:
            if let engram = engramPath, !engram.isEmpty {
                var isDir: ObjCBool = false
                let exists = FileManager.default.fileExists(atPath: engram, isDirectory: &isDir)
                let size = (try? FileManager.default.attributesOfItem(atPath: engram)[.size] as? NSNumber)?.int64Value ?? 0
                if !exists || isDir.boolValue || size <= 0 { return .fileNotFound(URL(fileURLWithPath: engram)) }
            }
            return .fileNotFound(URL(fileURLWithPath: modelPath ?? ""))
        case SANDRUNE_IOS_ERR_OOM_HEADROOM:
            return .oomHeadroomExceeded(requiredBytes: budget?.estimatedTotalBytes ?? 0, availableBytes: budget?.effectiveLimitBytes ?? 0, safetyHeadroomBytes: budget?.safetyHeadroomBytes ?? SandruneEngine.defaultSafetyHeadroomBytes)
        case SANDRUNE_IOS_ERR_MODEL_LOAD: return .modelLoadFailed(statusCode: status.rawValue, message: msg)
        case SANDRUNE_IOS_ERR_CONTEXT_INIT: return .contextInitFailed(statusCode: status.rawValue, message: msg)
        case SANDRUNE_IOS_ERR_TOKENIZE: return .tokenizeFailed(statusCode: status.rawValue, message: msg)
        case SANDRUNE_IOS_ERR_DECODE: return .decodeFailed(statusCode: status.rawValue, message: msg)
        case SANDRUNE_IOS_ERR_BUFFER_TOO_SMALL: return .bufferTooSmall(requiredBytes: requiredBytes)
        default: return .internalError(statusCode: status.rawValue, message: msg)
        }
    }

    func queryMemoryBudget(modelPath: String?, contextSize: UInt32, safetyHeadroomBytes: UInt64, kvBytesPerToken: UInt64) throws -> SandruneMemoryBudget {
        var raw = sandrune_ios_memory_budget_t()
        let status = modelPath.map { $0.withCString { sandrune_ios_memory_budget($0, contextSize, safetyHeadroomBytes, kvBytesPerToken, &raw) } }
            ?? sandrune_ios_memory_budget(nil, contextSize, safetyHeadroomBytes, kvBytesPerToken, &raw)
        guard status == SANDRUNE_IOS_OK else { throw Self.mapStatus(status, modelPath: modelPath) }
        return Self.convertBudget(raw)
    }

    func initializeContext(modelPath: String, engramPath: String?, contextSize: UInt32, safetyHeadroomBytes: UInt64, kvBytesPerToken: UInt64) throws -> (handle: OpaquePointer, budget: SandruneMemoryBudget) {
        guard FileManager.default.fileExists(atPath: modelPath) else { throw SandruneError.fileNotFound(URL(fileURLWithPath: modelPath)) }
        if let engram = engramPath, !FileManager.default.fileExists(atPath: engram) { throw SandruneError.fileNotFound(URL(fileURLWithPath: engram)) }
        var ctxPtr: OpaquePointer?
        var rawBudget = sandrune_ios_memory_budget_t()
        let status: sandrune_ios_status_t = modelPath.withCString { cModel in
            let invoke: (UnsafePointer<CChar>?) -> sandrune_ios_status_t = { cEngram in
                var cfg = sandrune_ios_default_config()
                cfg.model_path = cModel
                cfg.engram_path = cEngram
                cfg.context_size = contextSize
                cfg.safety_headroom_bytes = safetyHeadroomBytes
                cfg.kv_bytes_per_token = kvBytesPerToken
                return sandrune_ios_init(&cfg, &ctxPtr, &rawBudget)
            }
            return engramPath.map { $0.withCString(invoke) } ?? invoke(nil)
        }
        let budget = Self.convertBudget(rawBudget)
        guard status == SANDRUNE_IOS_OK, let validHandle = ctxPtr else {
            throw Self.mapStatus(status, modelPath: modelPath, engramPath: engramPath, budget: budget)
        }
        return (validHandle, budget)
    }

    func generateText(handle: OpaquePointer, prompt: String, maxTokens: Int32, temperature: Float, topP: Float) throws -> String {
        let maxRetryCapacity = 16 * 1024 * 1024
        var capacity = min(max(4096, Int(maxTokens) * 16), 262_144)
        for attempt in 0..<2 {
            var buffer = [CChar](repeating: 0, count: capacity)
            var bytesWritten = 0
            let status = prompt.withCString { cPrompt in
                buffer.withUnsafeMutableBufferPointer { sandrune_ios_generate(handle, cPrompt, maxTokens, temperature, topP, $0.baseAddress, $0.count, &bytesWritten) }
            }
            if status == SANDRUNE_IOS_OK {
                let written = min(max(0, bytesWritten), buffer.count)
                return buffer.withUnsafeBytes { String(decoding: UnsafeRawBufferPointer(start: $0.baseAddress, count: written), as: UTF8.self) }
            }
            if attempt == 0, status == SANDRUNE_IOS_ERR_BUFFER_TOO_SMALL, bytesWritten >= capacity, bytesWritten < maxRetryCapacity {
                capacity = bytesWritten + 1
                continue
            }
            throw Self.mapStatus(status, requiredBytes: bytesWritten)
        }
        throw SandruneError.bufferTooSmall(requiredBytes: capacity)
    }

    func freeContext(_ handle: OpaquePointer) { sandrune_ios_free(handle) }
}
#else
private struct UnavailableSandruneBackend: SandruneNativeBackend {
    func queryMemoryBudget(modelPath: String?, contextSize: UInt32, safetyHeadroomBytes: UInt64, kvBytesPerToken: UInt64) throws -> SandruneMemoryBudget { throw SandruneError.backendUnavailable }
    func initializeContext(modelPath: String, engramPath: String?, contextSize: UInt32, safetyHeadroomBytes: UInt64, kvBytesPerToken: UInt64) throws -> (handle: OpaquePointer, budget: SandruneMemoryBudget) { throw SandruneError.backendUnavailable }
    func generateText(handle: OpaquePointer, prompt: String, maxTokens: Int32, temperature: Float, topP: Float) throws -> String { throw SandruneError.backendUnavailable }
    func freeContext(_ handle: OpaquePointer) {}
}
#endif

private final class NativeContextBox: @unchecked Sendable {
    private var handle: OpaquePointer?
    private let releaseFn: @Sendable (OpaquePointer) -> Void
    private var explicitFiles: SandruneExplicitFiles?

    init(handle: OpaquePointer, explicitFiles: SandruneExplicitFiles? = nil, releaseFn: @escaping @Sendable (OpaquePointer) -> Void) {
        self.handle = handle
        self.explicitFiles = explicitFiles
        self.releaseFn = releaseFn
    }
    var pointer: OpaquePointer? { handle }
    func owns(_ files: SandruneExplicitFiles) -> Bool { explicitFiles?.lease === files.lease }
    func release() {
        if let active = handle {
            handle = nil
            releaseFn(active)
            // Only the actual context owner releases the lease, after mapped native state is freed.
            explicitFiles?.remove(); explicitFiles = nil
        }
    }
    deinit { release() }
}

public actor SandruneEngine {
    public static let defaultContextSize: UInt32 = 2048
    public static let defaultSafetyHeadroomBytes: UInt64 = 512 * 1024 * 1024
    public static let defaultKVBytesPerToken: UInt64 = 128 * 1024

    private let backend: any SandruneNativeBackend
    private var contextBox: NativeContextBox?
    public private(set) var lastMemoryBudget: SandruneMemoryBudget?

    public init() {
        #if canImport(Sandrune)
        self.backend = LiveSandruneBackend()
        #else
        self.backend = UnavailableSandruneBackend()
        #endif
    }
    internal init(backend: any SandruneNativeBackend) { self.backend = backend }
    deinit { contextBox?.release() }
    public var isLoaded: Bool { contextBox?.pointer != nil }

    @discardableResult
    public func load(modelURL: URL, contextSize: UInt32 = SandruneEngine.defaultContextSize, engramURL: URL? = nil, safetyHeadroomBytes: UInt64 = SandruneEngine.defaultSafetyHeadroomBytes, kvBytesPerToken: UInt64 = SandruneEngine.defaultKVBytesPerToken) async throws -> SandruneMemoryBudget {
        try loadContext(modelURL: modelURL, contextSize: contextSize, engramURL: engramURL, safetyHeadroomBytes: safetyHeadroomBytes, kvBytesPerToken: kvBytesPerToken, explicitFiles: nil)
    }

    // The actor takes ownership on entry, even on cancellation/failure. The view
    // model can be destroyed while an externally retained engine maps these files.
    internal func loadExplicit(_ files: SandruneExplicitFiles, originalURL: URL, expected: SandruneFileIdentity, contextSize: UInt32, kvBytesPerToken: UInt64) throws -> SandruneMemoryBudget {
        var transferred = false
        defer { if !transferred { files.remove() } }
        try Task.checkCancellation()
        guard contextBox == nil else { throw SandruneError.invalidArgument("Unload the current model before explicit KENG loading.") }
        guard try SandruneFileIdentity.capture(originalURL) == expected else { throw SandruneFileIdentity.changed }
        try files.verify()
        let budget = try loadContext(modelURL: files.model, contextSize: contextSize, engramURL: files.engram, safetyHeadroomBytes: Self.defaultSafetyHeadroomBytes, kvBytesPerToken: kvBytesPerToken, explicitFiles: files)
        transferred = true
        if Task.isCancelled { unloadExplicit(files); throw CancellationError() }
        return budget
    }

    internal func unloadExplicit(_ files: SandruneExplicitFiles) {
        if contextBox?.owns(files) == true { unload() }
    }

    private func loadContext(modelURL: URL, contextSize: UInt32, engramURL: URL?, safetyHeadroomBytes: UInt64, kvBytesPerToken: UInt64, explicitFiles: SandruneExplicitFiles?) throws -> SandruneMemoryBudget {
        guard modelURL.isFileURL, !modelURL.path.isEmpty else { throw SandruneError.invalidArgument("modelURL must be a local file URL") }
        guard contextSize > 0 else { throw SandruneError.invalidArgument("contextSize must be > 0") }
        if let engramURL = engramURL, (!engramURL.isFileURL || engramURL.path.isEmpty) {
            throw SandruneError.invalidArgument("engramURL must be a local file URL")
        }
        #if canImport(Sandrune)
        if backend is LiveSandruneBackend, sandrune_ios_heat_wait() != 0 { throw SandruneError.coolingDown }
        #endif
        unload()
        let result = try backend.initializeContext(modelPath: modelURL.path, engramPath: engramURL?.path, contextSize: contextSize, safetyHeadroomBytes: safetyHeadroomBytes, kvBytesPerToken: kvBytesPerToken)
        let capturedBackend = backend
        self.contextBox = NativeContextBox(handle: result.handle, explicitFiles: explicitFiles) { capturedBackend.freeContext($0) }
        self.lastMemoryBudget = result.budget
        return result.budget
    }

    public func generate(prompt: String, maxTokens: Int32 = 256, temperature: Float = 0.7, topP: Float = 0.9) async throws -> String {
        guard let handle = contextBox?.pointer else { throw SandruneError.modelNotLoaded }
        guard !prompt.isEmpty else { throw SandruneError.invalidArgument("prompt must not be empty") }
        guard maxTokens > 0 else { throw SandruneError.invalidArgument("maxTokens must be > 0") }
        return try backend.generateText(handle: handle, prompt: prompt, maxTokens: maxTokens, temperature: temperature, topP: topP)
    }

    func generate(draft: String, history: [SandruneChatMessage], maxTokens: Int32, temperature: Float, topP: Float) throws -> (String, SandruneReplyTiming?) {
        guard let handle = contextBox?.pointer else { throw SandruneError.modelNotLoaded }
        let trimmed = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard maxTokens > 0, !trimmed.isEmpty else {
            throw SandruneError.invalidArgument("Enter a prompt and a positive reply length.")
        }
        let session = backend as? ChatSessionBackend
        if history.isEmpty { session?.resetHistory(handle) }
        let prompt = session?.formatChat(handle, draft: trimmed, history: history).flatMap { $0.isEmpty ? nil : $0 }
            ?? (session?.usesLFMChat(handle) == true ? Self.lfmPrompt(trimmed, history: history) : trimmed)
        let text = try backend.generateText(handle: handle, prompt: prompt, maxTokens: maxTokens, temperature: temperature, topP: topP)
        return (text, session?.lastTiming(handle))
    }

    static func lfmPrompt(_ draft: String, history: [SandruneChatMessage]) -> String {
        let turns = history.compactMap { msg -> String? in
            switch msg.role {
            case .user: return "<|im_start|>user\n\(msg.content)<|im_end|>\n"
            case .assistant: return "<|im_start|>assistant\n<think></think>\(msg.content)<|im_end|>\n"
            case .system: return nil
            }
        }.joined()
        return "\(turns)<|im_start|>user\n\(draft)<|im_end|>\n<|im_start|>assistant\n<think></think>"
    }

    public func availableMemoryBytes() async -> UInt64 {
        (try? backend.queryMemoryBudget(modelPath: nil, contextSize: Self.defaultContextSize, safetyHeadroomBytes: Self.defaultSafetyHeadroomBytes, kvBytesPerToken: Self.defaultKVBytesPerToken))?.effectiveLimitBytes ?? 0
    }

    public func memoryBudget(forModelAt modelURL: URL, contextSize: UInt32 = SandruneEngine.defaultContextSize, safetyHeadroomBytes: UInt64 = SandruneEngine.defaultSafetyHeadroomBytes, kvBytesPerToken: UInt64 = SandruneEngine.defaultKVBytesPerToken) async throws -> SandruneMemoryBudget {
        guard modelURL.isFileURL, !modelURL.path.isEmpty else { throw SandruneError.invalidArgument("modelURL must be a local file URL") }
        return try backend.queryMemoryBudget(modelPath: modelURL.path, contextSize: contextSize, safetyHeadroomBytes: safetyHeadroomBytes, kvBytesPerToken: kvBytesPerToken)
    }

    public static func applyRuntimeTuneOverrides(kvMode: Int32 = 0, requestedCtx: UInt32 = 0, requestedBatch: UInt32 = 0, requestedThreads: UInt32 = 0, earlySubmitMode: Int32 = -1, reuseHistoryMode: Int32 = -1) {
        #if canImport(Sandrune)
        var ov = sandrune_ios_tune_overrides_t(kv_mode: kvMode, requested_ctx: requestedCtx, requested_batch: requestedBatch, requested_threads: requestedThreads, early_submit_mode: earlySubmitMode, reuse_history_mode: reuseHistoryMode)
        sandrune_ios_set_runtime_overrides(&ov)
        #endif
    }

    public static func applySamplerConfig(topK: Int32 = 40, minP: Float = 0.05, penaltyLastN: Int32 = 64, repeatPenalty: Float = 1.10, frequencyPenalty: Float = 0.0, presencePenalty: Float = 0.15) {
        #if canImport(Sandrune)
        var cfg = sandrune_ios_sampler_config_t(top_k: topK, min_p: minP, penalty_last_n: penaltyLastN, repeat_penalty: repeatPenalty, frequency_penalty: frequencyPenalty, presence_penalty: presencePenalty)
        sandrune_ios_set_sampler_config(&cfg)
        #endif
    }

    public static func applyReasoningBudget(_ maxReasoningTokens: Int32 = -1) {
        #if canImport(Sandrune)
        sandrune_ios_set_reasoning_budget(maxReasoningTokens)
        #endif
    }

    public func lastTuneSummary() -> String? {
        guard let handle = contextBox?.pointer, let session = backend as? ChatSessionBackend else { return nil }
        return session.lastTuneSummary(handle)
    }

    public func unload() {
        contextBox?.release()
        contextBox = nil
    }
}
