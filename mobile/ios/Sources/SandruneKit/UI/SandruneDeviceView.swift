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
        let defaults = UserDefaults.standard
        let kvOverride = Int32(defaults.integer(forKey: "sandrune.tune.kvMode"))
        let ctxOverride = UInt32(max(0, defaults.integer(forKey: "sandrune.tune.contextSize")))
        let esOverride: Int32 = defaults.object(forKey: "sandrune.tune.earlySubmit") == nil
            ? -1
            : Int32(defaults.integer(forKey: "sandrune.tune.earlySubmit"))
        SandruneEngine.applyRuntimeTuneOverrides(
            kvMode: kvOverride,
            requestedCtx: ctxOverride,
            earlySubmitMode: esOverride
        )
        model.contextSize = ctxOverride > 0 ? ctxOverride : 8192
        model.kvBytesPerToken = (kvOverride == 1) ? 131_072 : ((kvOverride == 2) ? 69_632 : 32_768)
        let savedMaxTok = defaults.integer(forKey: "sandrune.tune.maxTokens")
        model.maxTokens = savedMaxTok > 0 ? Int32(savedMaxTok) : 1024
        model.temperature = defaults.object(forKey: "sandrune.tune.temperature") == nil
            ? 0.7
            : Float(defaults.double(forKey: "sandrune.tune.temperature"))
        model.topP = 0.9
        model.useCustomRemoteSampling = defaults.bool(forKey: "sandrune.tune.useCustomRemoteSampling")
        model.appearance = SilicaAppearance(rawValue: UserDefaults.standard.string(forKey: "phoneTheme") ?? "") ?? .system
        _model = StateObject(wrappedValue: model)
    }

    private var baseAppView: some View {
        SandruneMobileAppView(viewModel: model)
            .environment(\.sandruneDictation, toggleDictation)
            .environment(\.sandruneVoiceListening, voice.state == .listening)
            .onChange(of: model.promptDraft) { (draft: String) in
                if draft != expectedDraft { voice.cancel() }
            }
            .onChange(of: model.loadedModelID) { (id: String?) in
                savedID = id ?? ""
            }
    }

    private var tunePersistedView: some View {
        baseAppView
            .onChange(of: model.contextSize) { (val: UInt32) in
                UserDefaults.standard.set(Int(val), forKey: "sandrune.tune.contextSize")
            }
            .onChange(of: model.maxTokens) { (val: Int32) in
                UserDefaults.standard.set(Int(val), forKey: "sandrune.tune.maxTokens")
            }
            .onChange(of: model.temperature) { (val: Float) in
                UserDefaults.standard.set(Double(val), forKey: "sandrune.tune.temperature")
            }
    }

    public var body: some View {
        tunePersistedView
            .onChange(of: model.useCustomRemoteSampling) { (val: Bool) in
                UserDefaults.standard.set(val, forKey: "sandrune.tune.useCustomRemoteSampling")
            }
            .onChange(of: model.appearance) { (appearance: SilicaAppearance) in
                UserDefaults.standard.set(appearance.rawValue, forKey: "phoneTheme")
            }
            .onChange(of: phase) { (phase: ScenePhase) in
                if phase == .background || (phase == .inactive && voice.state == .listening) {
                    voice.cancel()
                } else if phase == .active {
                    Task {
                        await model.loadPersistedModels()
                    }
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
                } else if model.models.isEmpty && !model.hasActiveInferenceTarget {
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
