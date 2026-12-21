#if os(iOS)
import Metal
import SwiftUI

/// Native app host. Embedders may still supply their own dictation provider
/// directly to SandruneMobileAppView instead.
@MainActor public struct SandruneDeviceView: View {
    @Environment(\.scenePhase) private var phase
    @StateObject private var model: SandruneMobileViewModel
    @StateObject private var voice = VoiceInput()
    @State private var expectedDraft = ""
    @State private var started = false
    @AppStorage("sandrune.selectedModelID") private var savedID = ""

    public init() {
        let model = SandruneMobileViewModel(
            deviceName: MTLCreateSystemDefaultDevice()?.name ?? "Apple GPU",
            models: [],
            kernelRecords: [SiliconKernelRecord(
                id: "local", kernelName: "Metal", bandwidthGBs: nil, roofPercent: nil
            )]
        )
        model.contextSize = 8192
        model.kvBytesPerToken = 32_768 // q4_0 KV + FlashAttention: saves ~768 MiB on 8 GB iPad M2
        model.maxTokens = 512
        model.temperature = 0
        model.topP = 1
        model.appearance = SilicaAppearance(rawValue: UserDefaults.standard.string(forKey: "phoneTheme") ?? "") ?? .system
        _model = StateObject(wrappedValue: model)
    }

    public var body: some View {
        SandruneMobileAppView(viewModel: model)
            .environment(\.sandruneDictation, toggleDictation)
            .environment(\.sandruneVoiceListening, voice.state == .listening)
            .onChange(of: model.promptDraft) { draft in
                if draft != expectedDraft { voice.cancel() }
            }
            .onChange(of: model.loadedModelID) { id in
                savedID = id ?? ""
            }
            .onChange(of: model.appearance) { appearance in
                UserDefaults.standard.set(appearance.rawValue, forKey: "phoneTheme")
            }
            .onChange(of: phase) { phase in
                if phase == .background || (phase == .inactive && voice.state == .listening) {
                    voice.cancel()
                }
            }
            .onDisappear {
                voice.cancel()
                model.beforeSend = nil
            }
            .onReceive(voice.$message) { message in
                if let message { model.statusError = message }
            }
            .task {
                model.beforeSend = { [weak voice] in voice?.cancel() }
                guard !started else { return }
                started = true
                await model.loadPersistedModels()
                guard !Task.isCancelled, model.loadedModelID == nil else { return }
                let preferred = model.models.first { $0.id == savedID }
                if let item = preferred {
                    await model.loadModel(item)
                } else if model.models.isEmpty {
                    model.selectedTab = .models
                }
            }
    }

    private func toggleDictation(_ draft: Binding<String>) {
        if voice.state == .listening {
            voice.stop()
            return
        }
        if voice.busy {
            voice.cancel()
            return
        }
        model.statusError = nil
        expectedDraft = draft.wrappedValue
        voice.start(expectedDraft) { text in
            guard !model.isGenerating, draft.wrappedValue == expectedDraft else {
                voice.cancel()
                return
            }
            expectedDraft = text
            draft.wrappedValue = text
        }
    }
}
#endif
