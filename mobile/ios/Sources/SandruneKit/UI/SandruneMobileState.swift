import Foundation

#if canImport(Combine)
import Combine
#endif

#if canImport(SwiftUI)
import SwiftUI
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

/// Model descriptor for local GGUF inference selection on iOS.
public struct SandruneModelItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let parameterScale: String
    public let quantFormat: String
    public let sizeGiB: Double
    public let fileURL: URL?

    public init(
        id: String,
        name: String,
        parameterScale: String,
        quantFormat: String,
        sizeGiB: Double,
        fileURL: URL? = nil
    ) {
        self.id = id
        self.name = name
        self.parameterScale = parameterScale
        self.quantFormat = quantFormat
        self.sizeGiB = sizeGiB
        self.fileURL = fileURL
    }

    public var estimatedBytes: UInt64 {
        UInt64(max(0.0, sizeGiB) * 1024.0 * 1024.0 * 1024.0)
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
    public let timestamp: Date

    public init(
        id: UUID = UUID(),
        role: Role,
        content: String,
        tokensPerSecond: Double? = nil,
        timestamp: Date = Date()
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.tokensPerSecond = tokensPerSecond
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
    @Published public var waveModeIndex: Int = 1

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
    @Published public var lastMemoryBudget: SandruneMemoryBudget?
    @Published public var availableBytes: UInt64 = 0
    @Published public var statusError: String?

    @Published public var contextSize: UInt32 = SandruneEngine.defaultContextSize
    @Published public var maxTokens: Int32 = 256
    @Published public var temperature: Float = 0.7
    @Published public var topP: Float = 0.9

    @Published public var promptDraft: String = ""
    @Published public var messages: [SandruneChatMessage] = []

    private let engine: SandruneEngine

    public init(
        engine: SandruneEngine = SandruneEngine(),
        deviceName: String = "Apple Silicon Metal",
        models: [SandruneModelItem] = SandruneModelItem.sampleCatalog,
        kernelRecords: [SiliconKernelRecord] = SiliconKernelRecord.defaultAppleMetalRecords
    ) {
        self.engine = engine
        self.deviceName = deviceName
        self.models = models
        self.selectedModelID = models.first?.id
        self.kernelRecords = kernelRecords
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

    public func refreshTelemetry() async {
        thermalLevel = SandruneThermalLevel.current
        availableBytes = await engine.availableMemoryBytes()
        if let model = selectedModel {
            if let url = model.fileURL {
                if let liveBudget = try? await engine.memoryBudget(
                    forModelAt: url,
                    contextSize: contextSize
                ) {
                    lastMemoryBudget = liveBudget
                    return
                }
            }
            let phys = ProcessInfo.processInfo.physicalMemory
            let fallbackAvailable = availableBytes > 0 ? availableBytes : (phys / 10) * 6
            lastMemoryBudget = SandruneMemoryBudget.evaluate(
                modelBytes: model.estimatedBytes,
                contextSize: contextSize,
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

    public func loadModel(_ item: SandruneModelItem, engramURL: URL? = nil) async {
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
            let budget = try await engine.load(
                modelURL: url,
                contextSize: contextSize,
                engramURL: engramURL
            )
            lastMemoryBudget = budget
            loadedModelID = item.id
            thermalLevel = SandruneThermalLevel.current
            SilicaHaptics.notifySuccess()
        } catch {
            if !(await engine.isLoaded) {
                loadedModelID = nil
            }
            statusError = error.localizedDescription
            SilicaHaptics.notifyWarning()
        }
    }

    public func unloadModel() async {
        await engine.unload()
        loadedModelID = nil
        SilicaHaptics.lightImpact()
    }

    public func sendPrompt() async {
        let trimmed = promptDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isGenerating else { return }
        statusError = nil
        promptDraft = ""

        messages.append(SandruneChatMessage(role: .user, content: trimmed))
        isGenerating = true
        let startTime = Date()
        defer { isGenerating = false }

        do {
            let output = try await engine.generate(
                prompt: trimmed,
                maxTokens: maxTokens,
                temperature: temperature,
                topP: topP
            )
            let elapsed = max(0.001, Date().timeIntervalSince(startTime))
            let approxTokens = max(1, output.split(whereSeparator: { $0.isWhitespace }).count)
            let tps = Double(approxTokens) / elapsed
            lastTokensPerSecond = tps
            thermalLevel = SandruneThermalLevel.current
            messages.append(
                SandruneChatMessage(
                    role: .assistant,
                    content: output,
                    tokensPerSecond: tps
                )
            )
            SilicaHaptics.lightImpact()
        } catch {
            statusError = error.localizedDescription
            messages.append(
                SandruneChatMessage(
                    role: .system,
                    content: error.localizedDescription
                )
            )
            SilicaHaptics.notifyWarning()
        }
    }

    public func clearConversation() {
        messages.removeAll()
        statusError = nil
    }
}
#endif
