import Foundation

#if canImport(SwiftUI)
import SwiftUI

#if canImport(UniformTypeIdentifiers)
import UniformTypeIdentifiers
#endif

/// Flagship Silica Reticle v4.1 native iOS SwiftUI entry point (Chat + Silicon Telemetry + Models).
public struct SandruneMobileAppView: View {
    @StateObject private var viewModel: SandruneMobileViewModel
    @Environment(\.colorScheme) private var colorScheme

    @MainActor
    public init(viewModel: SandruneMobileViewModel? = nil) {
        self._viewModel = StateObject(wrappedValue: viewModel ?? SandruneMobileViewModel())
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)

        TabView(selection: $viewModel.selectedTab) {
            ChatTabView(viewModel: viewModel)
                .tabItem {
                    Label(SandruneMobileTab.chat.title, systemImage: SandruneMobileTab.chat.systemImage)
                }
                .tag(SandruneMobileTab.chat)

            SiliconTelemetryTabView(viewModel: viewModel)
                .tabItem {
                    Label(SandruneMobileTab.silicon.title, systemImage: SandruneMobileTab.silicon.systemImage)
                }
                .tag(SandruneMobileTab.silicon)

            ModelsSettingsTabView(viewModel: viewModel)
                .tabItem {
                    Label(SandruneMobileTab.models.title, systemImage: SandruneMobileTab.models.systemImage)
                }
                .tag(SandruneMobileTab.models)
        }
        .tint(theme.accentCopper)
        .preferredColorScheme(viewModel.appearance.colorScheme)
        .task {
            await viewModel.loadPersistedModels()
            await viewModel.refreshTelemetry()
        }
    }
}

/// On-device Metal inference chat view.
public struct ChatTabView: View {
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

                composerBar(theme: theme)
            }
            .background(theme.background.ignoresSafeArea())
            .navigationTitle("SandRunes")
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    if !viewModel.messages.isEmpty {
                        Button("Clear") {
                            viewModel.clearConversation()
                        }
                        .font(SilicaTypography.captionMono)
                        .foregroundColor(theme.accentCopper)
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
                    Text(msg.content)
                        .font(SilicaTypography.body)
                        .foregroundColor(msg.role == .system ? theme.criticalRed : theme.textPrimary)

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
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(msg.role.rawValue): \(msg.content)")
    }

    private func composerBar(theme: SilicaTheme) -> some View {
        HStack(spacing: 10) {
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
            .disabled(viewModel.isGenerating || viewModel.promptDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            .accessibilityLabel("Send prompt")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(theme.surface)
    }
}

/// Silicon Telemetry tab featuring the Silica Reticle v4.1 roof gauge and kernel diagnostics.
public struct SiliconTelemetryTabView: View {
    @ObservedObject var viewModel: SandruneMobileViewModel
    @Environment(\.colorScheme) private var colorScheme

    public init(viewModel: SandruneMobileViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        let metrics = viewModel.roofMetrics

        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    SiliconRoofGaugeView(
                        metrics: metrics,
                        waveModeIndex: $viewModel.waveModeIndex
                    )

                    if viewModel.kernelRecords.count > 1 {
                        kernelSelector(theme: theme)
                    }

                    telemetryMarginsGrid(metrics: metrics, theme: theme)

                    analysisCard(metrics: metrics, theme: theme)

                    Text("*SLC marks effective rates assisted by the system-level cache. Tap the standing-wave canvas to cycle Chladni modes (2,3), (3,5), (4,5), and (3,7).")
                        .font(SilicaTypography.caption)
                        .foregroundColor(theme.textMuted)
                        .padding(.horizontal, 4)
                }
                .padding(16)
            }
            .background(theme.background.ignoresSafeArea())
            .navigationTitle("Silicon")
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
                    .disabled(viewModel.isLoadingModel)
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
#endif
