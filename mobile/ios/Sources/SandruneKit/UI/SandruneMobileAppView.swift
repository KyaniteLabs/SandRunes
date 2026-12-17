import Foundation

#if canImport(SwiftUI)
import SwiftUI

#if canImport(UniformTypeIdentifiers)
import UniformTypeIdentifiers
#endif

/// Flagship Silica Reticle v6.0 native iOS SwiftUI entry point (Chat + Silicon Telemetry + Models).
public struct SandruneMobileAppView: View {
    @State private var auxiliary: Int?
    private let dockTabs: [SandruneMobileTab] = [.silicon, .chat, .models]
    private let dockLabels = ["Roof", "Chat", "Models", "Code", "Evolve"]
    @StateObject private var viewModel: SandruneMobileViewModel
    @Environment(\.colorScheme) private var colorScheme

    @MainActor
    public init(viewModel: SandruneMobileViewModel? = nil) {
        self._viewModel = StateObject(wrappedValue: viewModel ?? SandruneMobileViewModel())
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)

        let active = auxiliary ?? dockTabs.firstIndex(of: viewModel.selectedTab) ?? 0
        VStack(spacing: 0) {
            Group {
                if active == 3 {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 12) {
                            Text("Code Mode / local roof receipts")
                            ForEach(viewModel.kernelRecords.indices, id: \.self) { i in
                                let rec = viewModel.kernelRecords[i]
                                RoofReceipt(kernel: rec.kernelName, percent: rec.roofPercent,
                                            assisted: rec.isSLCCacheAssisted, theme: theme)
                            }
                        }.padding()
                    }
                } else if active == 4 {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 12) {
                            Text("Evolve / local throughput history")
                            MemoryRail(viewModel: viewModel, theme: theme)
                            let rates = viewModel.messages.compactMap { $0.tokensPerSecond }
                            ForEach(rates.indices, id: \.self) { i in
                                Text(String(format: "Run %d    %.1f t/s", i+1, rates[i]))
                                    .font(SilicaTypography.telemetryMono)
                            }
                        }.padding()
                    }
                } else {
                    switch viewModel.selectedTab {
                    case .chat: ChatTabView(viewModel: viewModel)
                    case .silicon: SiliconTelemetryTabView(viewModel: viewModel)
                    case .models: ModelsSettingsTabView(viewModel: viewModel)
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            HStack(spacing: 0) {
                ForEach(dockLabels.indices, id: \.self) { i in
                    Button {
                        SilicaHaptics.selectionChanged()
                        auxiliary = i >= dockTabs.count ? i : nil
                        if i < dockTabs.count { viewModel.selectedTab = dockTabs[i] }
                    } label: {
                        VStack(spacing: 5) {
                            WaferRune(index: i).stroke(lineWidth: 1.6).frame(width: 24, height: 24)
                            Text(dockLabels[i]).font(SilicaTypography.microMono)
                            Rectangle().fill(active == i ? theme.accentCopper : Color.clear).frame(width: 32, height: 3)
                        }
                        .padding(.top, 8).frame(maxWidth: .infinity).contentShape(Rectangle())
                    }
                    .foregroundColor(active == i ? theme.accentCopper : theme.textMuted)
                    .accessibilityAddTraits(active == i ? .isSelected : [])
                }
            }.background(theme.surface)
        }
        .background(theme.background)
        .foregroundColor(theme.textPrimary)
        .tint(theme.accentCopper)
        .preferredColorScheme(viewModel.appearance.colorScheme)
        .task {
            await viewModel.loadPersistedModels()
            await viewModel.refreshTelemetry()
        }
    }
}

private struct WaferRune: Shape {
    let index: Int
    static let paths: [[[Int]]] = [
        [[2, 19, 2, 13, 9, 6, 14, 11, 20, 5, 20, 19], [16, 5, 20, 5, 20, 9]],
        [[3, 4, 21, 4, 21, 16, 12, 16, 7, 21, 7, 16, 3, 16, 3, 4], [7, 10, 17, 10]],
        [[5, 5, 19, 5, 19, 19, 5, 19, 5, 5], [9, 2, 9, 5], [15, 2, 15, 5], [9, 19, 9, 22], [15, 19, 15, 22], [2, 9, 5, 9], [2, 15, 5, 15], [19, 9, 22, 9], [19, 15, 22, 15]],
        [[8, 7, 3, 12, 8, 17], [16, 7, 21, 12, 16, 17], [12, 4, 12, 20]],
        [[3, 18, 10, 11, 14, 15, 21, 8], [15, 8, 21, 8, 21, 14], [3, 7, 7, 7, 7, 3]],
    ]

    func path(in rect: CGRect) -> Path {
        var path = Path()
        let unit = rect.width / 24
        for line in Self.paths[index] {
            path.move(to: CGPoint(x: CGFloat(line[0])*unit, y: CGFloat(line[1])*unit))
            for i in stride(from: 2, to: line.count, by: 2) {
                path.addLine(to: CGPoint(x: CGFloat(line[i])*unit, y: CGFloat(line[i+1])*unit))
            }
        }
        return path
    }
}

/// On-device Metal inference chat view.
public struct ChatTabView: View {
    @Environment(\.sandruneDictation) private var dictate
    @Environment(\.sandruneVoiceListening) private var listening
    @ObservedObject var viewModel: SandruneMobileViewModel
    @Environment(\.colorScheme) private var colorScheme

    public init(viewModel: SandruneMobileViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)

        NavigationStack {
            VStack(spacing: 0) {
                telemetryStrip(theme: theme)

                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 12) {
                            if viewModel.messages.isEmpty {
                                emptyConversationCard(theme: theme)
                            } else {
                                ForEach(viewModel.messages) { msg in
                                    messageBubble(msg, theme: theme)
                                        .id(msg.id)
                                }
                            }
                        }
                        .padding(16)
                    }
                    .onChange(of: viewModel.messages.count) { _ in
                        if let lastID = viewModel.messages.last?.id {
                            proxy.scrollTo(lastID, anchor: .bottom)
                        }
                    }
                }

                Divider()
                    .overlay(theme.borderHairline)

                if viewModel.isGenerating { StreamingOutput(theme: theme) }
                if let error = viewModel.statusError {
                    Text(error)
                        .font(SilicaTypography.captionMono)
                        .foregroundColor(theme.criticalRed)
                        .padding(.horizontal)
                }
                composerBar(theme: theme)
            }
            .background(theme.background.ignoresSafeArea())
            .navigationTitle("SandRunes")
            .onDisappear { viewModel.beforeSend?() }
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    if !viewModel.messages.isEmpty {
                        Button("Clear") {
                            viewModel.clearConversation()
                        }
                        .font(SilicaTypography.captionMono)
                        .foregroundColor(theme.accentCopper)
                        .disabled(viewModel.isGenerating || viewModel.isLoadingModel)
                        .accessibilityLabel("Clear conversation")
                    }
                }
            }
        }
    }

    private func telemetryStrip(theme: SilicaTheme) -> some View {
        let metrics = viewModel.roofMetrics
        return HStack(spacing: 10) {
            Circle()
                .fill(viewModel.loadedModel != nil ? theme.roofVerified : theme.slcAmber)
                .frame(width: 8, height: 8)

            Text(viewModel.loadedModel.map { "\($0.name) \($0.parameterScale)" } ?? "No model loaded")
                .font(SilicaTypography.captionMono.weight(.medium))
                .foregroundColor(theme.textPrimary)
                .lineLimit(1)

            Spacer()

            if let tps = viewModel.lastTokensPerSecond {
                Text(String(format: "%.1f t/s", tps))
                    .font(SilicaTypography.captionMono)
                    .foregroundColor(theme.accentCopper)
            }

            Text(metrics.memoryPathBadge)
                .font(SilicaTypography.microMono.weight(.semibold))
                .foregroundColor(metrics.isSLCCacheAssisted ? theme.slcBadgeText : theme.roofVerified)
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background((metrics.isSLCCacheAssisted ? theme.slcAmber : theme.roofVerified).opacity(0.15))
                .clipShape(Capsule())
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(theme.surface)
        .overlay(
            Rectangle()
                .frame(height: 1)
                .foregroundColor(theme.borderHairline),
            alignment: .bottom
        )
        .accessibilityElement(children: .combine)
    }

    private func emptyConversationCard(theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("LOCAL METAL INFERENCE")
                .font(SilicaTypography.microMono.weight(.semibold))
                .tracking(1.0)
                .foregroundColor(theme.textMuted)

            Text(viewModel.loadedModel != nil ? "Ready for prompts." : "Load a local GGUF model to start.")
                .font(SilicaTypography.cardTitle)
                .foregroundColor(theme.textPrimary)

            Text("Inference runs directly on Apple Silicon via Metal with Jetsam memory headroom enforcement.")
                .font(SilicaTypography.body)
                .foregroundColor(theme.textSecondary)

            if viewModel.loadedModel == nil {
                Button {
                    viewModel.selectedTab = .models
                    SilicaHaptics.selectionChanged()
                } label: {
                    Text("Open Models")
                        .font(SilicaTypography.captionMono.weight(.semibold))
                        .foregroundColor(theme.onAccent)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 10)
                        .background(theme.accentCopper)
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                }
                .padding(.top, 4)
                .accessibilityHint("Switch to Models tab to select a local GGUF model")
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .silicaCard()
    }

    private func messageBubble(_ msg: SandruneChatMessage, theme: SilicaTheme) -> some View {
        VStack(alignment: msg.role == .user ? .trailing : .leading, spacing: 4) {
            HStack {
                if msg.role == .user { Spacer(minLength: 32) }
                VStack(alignment: .leading, spacing: 6) {
                    if msg.role == .assistant {
                        AgentOutput(content: msg.content, theme: theme)
                    } else {
                        Text(msg.content)
                            .font(SilicaTypography.body)
                            .foregroundColor(msg.role == .system ? theme.criticalRed : theme.textPrimary)
                    }
                    if let tps = msg.tokensPerSecond {
                        Text(String(format: "%.1f t/s \u{00B7} Metal", tps))
                            .font(SilicaTypography.microMono)
                            .foregroundColor(theme.textMuted)
                    }
                }
                .padding(12)
                .background(msg.role == .user ? theme.accentCopper.opacity(0.18) : theme.surface)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(
                            msg.role == .user ? theme.accentCopper.opacity(0.45) : theme.borderHairline,
                            lineWidth: 1
                        )
                )
                if msg.role != .user { Spacer(minLength: 32) }
            }
        }
        .accessibilityElement(children: .contain)
    }

    private func composerBar(theme: SilicaTheme) -> some View {
        HStack(spacing: 10) {
            if let dictate = dictate {
                Button { dictate($viewModel.promptDraft) } label: {
                    Image(systemName: listening ? "stop.circle.fill" : "mic").frame(width: 44, height: 44)
                }
                .accessibilityLabel(listening ? "Stop dictation" : "Dictate locally")
                .disabled(viewModel.isGenerating || viewModel.isLoadingModel)
            }
            TextField("Ask local model...", text: $viewModel.promptDraft, axis: .vertical)
                .lineLimit(1...4)
                .font(SilicaTypography.body)
                .padding(.horizontal, 12)
                .padding(.vertical, 10)
                .silicaInstrumentWell(cornerRadius: 12)
                .accessibilityLabel("Prompt input")

            Button {
                Task { await viewModel.sendPrompt() }
            } label: {
                if viewModel.isGenerating {
                    ProgressView()
                        .tint(theme.onAccent)
                        .frame(width: 44, height: 44)
                } else {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(theme.onAccent)
                        .frame(width: 44, height: 44)
                }
            }
            .background(theme.accentCopper)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .disabled(viewModel.isGenerating || viewModel.isLoadingModel || viewModel.promptDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            .accessibilityLabel("Send prompt")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(theme.surface)
    }
}

/// Silicon Telemetry tab featuring the Silica Reticle v6.0 roof gauge and kernel diagnostics.
public struct SiliconTelemetryTabView: View {
    @Environment(\.sandruneStream) private var stream
    @Environment(\.sandruneVoiceListening) private var voiceListening
    @ObservedObject var viewModel: SandruneMobileViewModel
    @Environment(\.colorScheme) private var colorScheme

    public init(viewModel: SandruneMobileViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        let metrics = viewModel.roofMetrics
        let streamingActive = viewModel.isGenerating && stream?.text.isEmpty == false

        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    SiliconRoofGaugeView(
                        metrics: metrics,
                        waveMode: .live(
                            roofPct: metrics.roofPercent,
                            thinkingActive: viewModel.isGenerating && !streamingActive,
                            streamingActive: streamingActive,
                            voiceListening: voiceListening
                        )
                    )

                    MemoryRail(viewModel: viewModel, theme: theme)
                    if viewModel.isGenerating { StreamingOutput(theme: theme) }
                    if let last = viewModel.messages.last, last.role == .assistant {
                        AgentOutput(content: last.content, theme: theme).id(last.id)
                    }
                    RoofReceipt(kernel: metrics.kernelName, percent: metrics.roofPercent,
                                assisted: metrics.isSLCCacheAssisted, theme: theme)

                    if viewModel.kernelRecords.count > 1 {
                        kernelSelector(theme: theme)
                    }

                    telemetryMarginsGrid(metrics: metrics, theme: theme)

                    analysisCard(metrics: metrics, theme: theme)

                    Text("*SLC marks effective rates assisted by the system-level cache. Tap the plate to pause or resume motion. Harmonics follow activity and memory roof utilization.")
                        .font(SilicaTypography.caption)
                        .foregroundColor(theme.textMuted)
                        .padding(.horizontal, 4)
                }
                .padding(16)
            }
            .background(theme.background.ignoresSafeArea())
            .navigationTitle("Roof")
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    Button {
                        Task { await viewModel.refreshTelemetry() }
                        SilicaHaptics.lightImpact()
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .accessibilityLabel("Refresh silicon telemetry")
                }
            }
        }
    }

    private func kernelSelector(theme: SilicaTheme) -> some View {
        HStack(spacing: 4) {
            ForEach(Array(viewModel.kernelRecords.enumerated()), id: \.element.id) { idx, record in
                let isSelected = (idx == viewModel.selectedKernelIndex)
                Button {
                    viewModel.selectKernel(index: idx)
                } label: {
                    Text(record.kernelName)
                        .font(SilicaTypography.captionMono.weight(isSelected ? .semibold : .regular))
                        .foregroundColor(isSelected ? theme.textPrimary : theme.textMuted)
                        .frame(maxWidth: .infinity)
                        .frame(minHeight: 40)
                        .background(isSelected ? theme.surface : Color.clear)
                        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                }
                .accessibilityAddTraits(isSelected ? .isSelected : [])
                .accessibilityLabel("Kernel \(record.kernelName)")
            }
        }
        .padding(4)
        .silicaInstrumentWell(cornerRadius: 12)
    }

    private func telemetryMarginsGrid(metrics: SiliconRoofMetrics, theme: SilicaTheme) -> some View {
        let floorText = metrics.marginAboveFloor.map { String(format: "%+.1f pt", $0) } ?? "--"
        let goalText = metrics.marginToGoal.map { String(format: "%.1f pt", max(0.0, $0)) } ?? "--"
        let availGiB = Double(viewModel.availableBytes) / (1024.0 * 1024.0 * 1024.0)
        let memText = viewModel.availableBytes > 0 ? String(format: "%.2f GiB", availGiB) : "Pending"

        return LazyVGrid(
            columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)],
            spacing: 12
        ) {
            metricTile(
                label: "Above 99.0% floor",
                value: floorText,
                accent: (metrics.marginAboveFloor ?? -1) >= 0 ? theme.roofVerified : theme.accentCopper,
                theme: theme
            )
            metricTile(
                label: "To 99.9% goal",
                value: goalText,
                accent: theme.textPrimary,
                theme: theme
            )
            metricTile(
                label: "Jetsam budget",
                value: memText,
                accent: theme.textPrimary,
                theme: theme
            )
            metricTile(
                label: "Thermal state",
                value: metrics.thermalLevel.label,
                accent: metrics.thermalLevel == .nominal ? theme.roofVerified : theme.slcAmber,
                theme: theme
            )
        }
    }

    private func metricTile(label: String, value: String, accent: Color, theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(label)
                .font(SilicaTypography.caption)
                .foregroundColor(theme.textMuted)
            Text(value)
                .font(SilicaTypography.telemetryValue)
                .foregroundColor(accent)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .silicaCard(cornerRadius: 12)
        .accessibilityElement(children: .combine)
    }

    private func analysisCard(metrics: SiliconRoofMetrics, theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("KERNEL ANALYSIS")
                .font(SilicaTypography.microMono.weight(.semibold))
                .tracking(1.0)
                .foregroundColor(theme.textMuted)

            Text(analysisHeadline(metrics: metrics))
                .font(SilicaTypography.sectionHeader)
                .foregroundColor(theme.textPrimary)

            Text(analysisBody(metrics: metrics))
                .font(SilicaTypography.body)
                .foregroundColor(theme.textSecondary)
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .silicaCard()
    }

    private func analysisHeadline(metrics: SiliconRoofMetrics) -> String {
        if metrics.isSLCCacheAssisted {
            return "Cache changes the comparison."
        }
        if let gap = metrics.marginToGoal {
            if gap <= 0.0 {
                return "Roof goal reached."
            }
            return String(format: "%.1f points to goal.", gap)
        }
        return "Reference roof required."
    }

    private func analysisBody(metrics: SiliconRoofMetrics) -> String {
        if metrics.isSLCCacheAssisted {
            let ref = metrics.dramReferenceGBs.map { String(format: "%.1f GB/s", $0) } ?? "the measured DRAM roof"
            return "The system-level cache lifts effective throughput above \(ref). Report this figure with the *SLC marker rather than claiming higher DRAM bandwidth."
        }
        if let above = metrics.marginAboveFloor {
            if above >= 0.0 {
                return String(format: "The %@ kernel clears the 99.0%% floor by %.1f percentage points on %@.", metrics.kernelName, above, metrics.backendLabel)
            }
            return String(format: "The %@ kernel sits %.1f percentage points below the 99.0%% floor.", metrics.kernelName, abs(above))
        }
        return "Run a matching cold-DRAM roof calibration on this device to calculate the exact roof percentage."
    }
}

/// Models & Settings tab with Jetsam memory budget meter, GGUF selector, and appearance toggle.
public struct ModelsSettingsTabView: View {
    @ObservedObject var viewModel: SandruneMobileViewModel
    @Environment(\.colorScheme) private var colorScheme
    @State private var isShowingFileImporter: Bool = false

    public init(viewModel: SandruneMobileViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)

        #if canImport(UniformTypeIdentifiers)
        modelsNavigationStack(theme: theme)
            .fileImporter(
                isPresented: $isShowingFileImporter,
                allowedContentTypes: [.data, .item],
                allowsMultipleSelection: false
            ) { result in
                switch result {
                case .success(let urls):
                    if let pickedURL = urls.first {
                        Task {
                            if await viewModel.importLocalModel(from: pickedURL) != nil {
                                await viewModel.refreshTelemetry()
                            }
                        }
                    }
                case .failure(let error):
                    viewModel.statusError = "Failed to import GGUF model: \(error.localizedDescription)"
                    SilicaHaptics.notifyWarning()
                }
            }
        #else
        modelsNavigationStack(theme: theme)
        #endif
    }

    private func modelsNavigationStack(theme: SilicaTheme) -> some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    memoryBudgetCard(theme: theme)

                    if let err = viewModel.statusError {
                        Text(err)
                            .font(SilicaTypography.captionMono)
                            .foregroundColor(theme.criticalRed)
                            .padding(12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .silicaCard(cornerRadius: 10)
                    }

                    modelCatalogCard(theme: theme)

                    settingsCard(theme: theme)
                }
                .padding(16)
            }
            .background(theme.background.ignoresSafeArea())
            .navigationTitle("Models")
        }
    }

    private func memoryBudgetCard(theme: SilicaTheme) -> some View {
        let budget = viewModel.lastMemoryBudget
        let totalGiB = Double(budget?.estimatedTotalBytes ?? 0) / (1024.0 * 1024.0 * 1024.0)
        let defaultLimitBytes: UInt64 = UInt64(4) * 1024 * 1024 * 1024
        let limitGiB = max(0.1, Double(budget?.effectiveLimitBytes ?? defaultLimitBytes) / (1024.0 * 1024.0 * 1024.0))
        let fraction = max(0.0, min(1.0, totalGiB / limitGiB))
        let fits = budget?.fitsInBudget ?? true

        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("JETSAM MEMORY BUDGET")
                    .font(SilicaTypography.microMono.weight(.semibold))
                    .tracking(1.0)
                    .foregroundColor(theme.textMuted)
                Spacer()
                Text(fits ? "FITS HEADROOM" : "EXCEEDS LIMIT")
                    .font(SilicaTypography.microMono.weight(.semibold))
                    .foregroundColor(fits ? theme.roofVerified : theme.criticalRed)
            }

            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(String(format: "%.2f GiB", totalGiB))
                    .font(SilicaTypography.telemetryValue)
                    .foregroundColor(theme.textPrimary)
                Text(String(format: "of %.2f GiB limit (512 MiB headroom)", limitGiB))
                    .font(SilicaTypography.caption)
                    .foregroundColor(theme.textMuted)
            }

            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                        .fill(theme.borderHairline)
                        .frame(height: 8)
                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                        .fill(fits ? theme.accentCopper : theme.criticalRed)
                        .frame(width: geo.size.width * fraction, height: 8)
                }
            }
            .frame(height: 8)
        }
        .padding(16)
        .silicaInstrumentWell(cornerRadius: 14)
        .accessibilityElement(children: .combine)
    }

    private func modelCatalogCard(theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("LOCAL GGUF LIBRARY")
                    .font(SilicaTypography.microMono.weight(.semibold))
                    .tracking(1.0)
                    .foregroundColor(theme.textMuted)
                Spacer()
                #if canImport(UniformTypeIdentifiers)
                Button {
                    isShowingFileImporter = true
                    SilicaHaptics.selectionChanged()
                } label: {
                    Label("Import GGUF", systemImage: "folder.badge.plus")
                        .font(SilicaTypography.captionMono.weight(.semibold))
                        .foregroundColor(theme.accentCopper)
                }
                .disabled(viewModel.isLoadingModel || viewModel.isGenerating)
                .accessibilityLabel("Import local GGUF model")
                .accessibilityHint("Opens Files to import a local GGUF model")
                #endif
            }

            ForEach(viewModel.models) { item in
                let isSelected = (viewModel.selectedModelID == item.id)
                let isLoaded = (viewModel.loadedModelID == item.id)

                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("\(item.name) \u{00B7} \(item.parameterScale)")
                            .font(SilicaTypography.cardTitle)
                            .foregroundColor(isSelected ? theme.accentCopper : theme.textPrimary)
                        Text(item.quantFormat)
                            .font(SilicaTypography.captionMono)
                            .foregroundColor(theme.textMuted)
                    }

                    Spacer()

                    Text(String(format: "%.1f GiB", item.sizeGiB))
                        .font(SilicaTypography.telemetryMono)
                        .foregroundColor(theme.textSecondary)

                    Button {
                        Task {
                            if isLoaded {
                                await viewModel.unloadModel()
                            } else {
                                await viewModel.loadModel(item)
                            }
                        }
                    } label: {
                        Text(isLoaded ? "Unload" : "Load")
                            .font(SilicaTypography.captionMono.weight(.semibold))
                            .foregroundColor(isLoaded ? theme.textPrimary : theme.onAccent)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 8)
                            .background(isLoaded ? theme.surfaceWell : theme.accentCopper)
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                    }
                    .disabled(viewModel.isLoadingModel || viewModel.isGenerating)
                    .accessibilityLabel("\(isLoaded ? "Unload" : "Load") \(item.name) \(item.parameterScale)")
                }
                .padding(.vertical, 8)
                .contentShape(Rectangle())
                .onTapGesture {
                    viewModel.selectedModelID = item.id
                    Task { await viewModel.refreshTelemetry() }
                    SilicaHaptics.selectionChanged()
                }

                if item.id != viewModel.models.last?.id {
                    Divider()
                        .overlay(theme.borderHairline)
                }
            }
        }
        .padding(16)
        .silicaCard()
    }

    private func settingsCard(theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("APPEARANCE & RUNTIME")
                .font(SilicaTypography.microMono.weight(.semibold))
                .tracking(1.0)
                .foregroundColor(theme.textMuted)

            Picker("Appearance", selection: $viewModel.appearance) {
                ForEach(SilicaAppearance.allCases) { mode in
                    Text(mode.displayName).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .accessibilityLabel("Theme appearance")

            HStack {
                Text("Context window")
                    .font(SilicaTypography.body)
                    .foregroundColor(theme.textSecondary)
                Spacer()
                Text("\(viewModel.contextSize) tokens")
                    .font(SilicaTypography.telemetryMono)
                    .foregroundColor(theme.textPrimary)
            }

            HStack {
                Text("Max generation")
                    .font(SilicaTypography.body)
                    .foregroundColor(theme.textSecondary)
                Spacer()
                Text("\(viewModel.maxTokens) tokens")
                    .font(SilicaTypography.telemetryMono)
                    .foregroundColor(theme.textPrimary)
            }
        }
        .padding(16)
        .silicaCard()
    }
}

private struct RoofReceipt: View {
    let kernel: String
    let percent: Double?
    let assisted: Bool
    let theme: SilicaTheme

    var body: some View {
        HStack {
            Text(verbatim: "sr.roof(\"\(kernel)\")").foregroundColor(theme.accentCopper)
            Spacer()
            Text(assisted ? "*SLC" : (percent.map { String(format: "%.1f%%", $0) } ?? "Unavailable"))
                .foregroundColor(theme.textPrimary)
        }
        .font(SilicaTypography.captionMono).padding(12).background(theme.surfaceWell)
    }
}

/// A streaming host supplies its current turn separately from completed engine messages.
public struct SandruneStreamSnapshot: Sendable {
    public let reasoningText: String
    public let text: String
    public let reasoningTokenCount: Int?

    public init(reasoningText: String, text: String, reasoningTokenCount: Int? = nil) {
        self.reasoningText = reasoningText
        self.text = text
        self.reasoningTokenCount = reasoningTokenCount
    }
}

private enum VoiceListeningKey: EnvironmentKey {
    static let defaultValue = false
}

private enum DictationKey: EnvironmentKey {
    static let defaultValue: ((Binding<String>) -> Void)? = nil
}

private enum StreamKey: EnvironmentKey {
    static let defaultValue: SandruneStreamSnapshot? = nil
}

public extension EnvironmentValues {
    /// The host owns local speech capture and can update the draft without sending it.
    var sandruneDictation: ((Binding<String>) -> Void)? {
        get { self[DictationKey.self] }
        set { self[DictationKey.self] = newValue }
    }


    /// Set by the local capture host while the microphone is listening.
    var sandruneVoiceListening: Bool {
        get { self[VoiceListeningKey.self] }
        set { self[VoiceListeningKey.self] = newValue }
    }

    var sandruneStream: SandruneStreamSnapshot? {
        get { self[StreamKey.self] }
        set { self[StreamKey.self] = newValue }
    }
}

private struct StreamingOutput: View {
    @Environment(\.sandruneStream) private var stream
    let theme: SilicaTheme

    var body: some View {
        if let stream = stream {
            ScrollView {
                AgentOutput(content: stream.text, theme: theme, stream: stream)
                WaferCursor(theme: theme)
            }
            .frame(maxHeight: 220)
        } else {
            WaferCursor(theme: theme)
        }
    }
}

private struct WaferCursor: View {
    let theme: SilicaTheme
    @Environment(\.accessibilityReduceMotion) private var reduced
    @State private var lit = true

    var body: some View {
        Text(lit || reduced ? "Generating \u{258C}" : "Generating ")
            .font(SilicaTypography.captionMono).foregroundColor(theme.euvCyan)
            .task(id: reduced) {
                guard !reduced else { return }
                while !Task.isCancelled {
                    do { try await Task.sleep(nanoseconds: 500_000_000) } catch { return }
                    lit.toggle()
                }
            }
    }
}

private struct AgentOutput: View {
    let content: String
    let theme: SilicaTheme
    var stream: SandruneStreamSnapshot? = nil
    @State private var expanded = false
    private static let thought = try! NSRegularExpression(pattern: #"(?is)<(think|thinking)>(.*?)(?:</\1>|$)"#)

    var body: some View {
        let range = NSRange(content.startIndex..., in: content)
        let reasoningText = stream?.reasoningText ?? Self.thought.matches(in: content, range: range).compactMap { match in
            Range(match.range(at: 2), in: content).map { String(content[$0]) }
        }.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        let text = stream?.text ?? Self.thought.stringByReplacingMatches(in: content, range: range, withTemplate: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        VStack(alignment: .leading, spacing: 8) {
            if !reasoningText.isEmpty {
                let count = stream?.reasoningTokenCount.map { String($0) }
                    ?? "~" + String(reasoningText.split(whereSeparator: { $0.isWhitespace }).count)
                VStack(alignment: .leading, spacing: 0) {
                    Button { expanded.toggle() } label: {
                        Text(verbatim: (expanded ? "- " : "+ ") + "<THINKING TRACE>  \(count) tok")
                            .frame(maxWidth: .infinity, minHeight: 48, alignment: .leading)
                            .contentShape(Rectangle())
                    }
                    .foregroundColor(theme.euvCyan)
                    .accessibilityValue(expanded ? "Expanded" : "Collapsed")
                    if expanded {
                        Text(verbatim: reasoningText).foregroundColor(theme.textSecondary).padding(.bottom, 10)
                    }
                }
                .font(SilicaTypography.captionMono).padding(.horizontal, 10).background(theme.euvCyanSoft)
                .overlay(alignment: .leading) { Rectangle().fill(theme.euvCyan).frame(width: 2) }
            }
            if !text.isEmpty { Text(verbatim: text).font(SilicaTypography.body).foregroundColor(theme.textPrimary) }
        }
    }
}

private func sparkline(_ samples: [Double]) -> String {
    let peak = max(0.001, samples.max() ?? 0)
    let recent = Array(samples.suffix(20))
    let left = [0, 64, 68, 70, 71]
    let right = [0, 128, 160, 176, 184]
    func level(_ i: Int) -> Int {
        guard i < recent.count else { return 0 }
        return min(4, max(0, Int((recent[i] / peak * 4).rounded())))
    }
    return stride(from: 0, to: recent.count, by: 2).map { i in
        String(UnicodeScalar(0x2800 + left[level(i)] + right[level(i+1)])!)
    }.joined()
}

private struct MemoryRail: View {
    @Environment(\.accessibilityReduceMotion) private var reduced
    @State private var visible = 0
    @ObservedObject var viewModel: SandruneMobileViewModel
    let theme: SilicaTheme

    var body: some View {
        let budget = viewModel.lastMemoryBudget
        let total = Double(budget?.estimatedTotalBytes ?? 0) / 1073741824
        let limit = Double(budget?.effectiveLimitBytes ?? 0) / 1073741824
        let rawRatio = limit > 0 ? (total / limit) : 0
        let clampedRatio = rawRatio.isFinite ? max(0.0, min(1.0, rawRatio)) : 0.0
        let used = Int(clampedRatio * 16.0)
        let history = viewModel.messages.compactMap { $0.tokensPerSecond }
        VStack(spacing: 6) {
            HStack {
                Text(viewModel.loadedModel?.name ?? "No model loaded")
                Spacer()
                if let rate = viewModel.lastTokensPerSecond {
                    Text(String(format: "%.1f t/s", rate)).foregroundColor(theme.roofVerified)
                }
            }
            HStack(spacing: 3) {
                ForEach(0..<16, id: \.self) { i in
                    Rectangle().fill(segment(i, used: used, fits: budget?.fitsInBudget ?? true)).frame(height: 7)
                }
            }.accessibilityHidden(true)
            HStack {
                Text(limit > 0 ? String(format: "Jetsam %.1f / %.1f GiB", total, limit) : "Jetsam unavailable")
                    .font(SilicaTypography.microMono).foregroundColor(theme.textSecondary)
                Spacer()
                Text(sparkline(reduced ? history : Array(history.prefix(visible))))
                    .foregroundColor(theme.euvCyan).accessibilityHidden(true)
                    .task(id: reduced ? nil : history) {
                        guard !reduced else { return }
                        visible = max(0, history.count - 20)
                        while visible < history.count {
                            do { try await Task.sleep(nanoseconds: 55_000_000) } catch { return }
                            visible += 1
                        }
                    }
            }
        }
        .font(SilicaTypography.captionMono)
    }

    private func segment(_ i: Int, used: Int, fits: Bool) -> Color {
        if i >= used { return theme.borderHairline }
        if !fits { return theme.criticalRed }
        if i == used-1 { return theme.euvCyan }
        if i == used-2 { return theme.accentCopper }
        return theme.roofVerified
    }
}
#endif
