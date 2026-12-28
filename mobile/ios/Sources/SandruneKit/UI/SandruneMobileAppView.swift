import Foundation

#if canImport(SwiftUI)
import SwiftUI

#if canImport(UniformTypeIdentifiers)
import UniformTypeIdentifiers
#endif

private let tabletLayoutMinWidth: CGFloat = 720
private let phoneLandscapeMaxHeight: CGFloat = 520
private let gibBytes: Double = 1073741824.0
private let footNoteCopy = "*SLC marks effective rates assisted by the system-level cache. Tap the plate to pause or resume motion. Harmonics follow activity and memory roof utilization."

/// Intrinsic viewport geometry driving phone portrait, phone landscape, tablet portrait, and tablet landscape layouts.
public struct SilicaViewportClass: Equatable, Sendable {
    public let width: CGFloat
    public let height: CGFloat

    public init(width: CGFloat, height: CGFloat) {
        self.width = width
        self.height = height
    }

    public var isWide: Bool { width >= tabletLayoutMinWidth }
    public var isCompactHeight: Bool { height > 0 && height < phoneLandscapeMaxHeight }
    public var useNavRail: Bool { isWide || (width >= 600 && isCompactHeight) }
    public var useTwoPane: Bool { isWide && !isCompactHeight }
    public var isLandscapeTablet: Bool { isWide && width > height && !isCompactHeight }
    public var heroStageHeight: CGFloat {
        isCompactHeight ? 184 : (isLandscapeTablet ? 228 : (isWide ? 236 : 216))
    }
}

private func formatOptional(_ value: Double?, _ fmt: String, fallback: String = "--") -> String {
    value.map { String(format: fmt, $0) } ?? fallback
}

@MainActor private func liveWaveMode(viewModel: SandruneMobileViewModel, stream: SandruneStreamSnapshot?, voiceListening: Bool) -> ChladniMode {
    let streamingActive = viewModel.isGenerating && stream?.text.isEmpty == false
    return ChladniMode.live(
        roofPct: viewModel.roofMetrics.roofPercent,
        thinkingActive: viewModel.isGenerating && !streamingActive,
        streamingActive: streamingActive,
        voiceListening: voiceListening
    )
}

#if canImport(UniformTypeIdentifiers)
@MainActor
private func handleModelImport(_ result: Result<[URL], Error>, viewModel: SandruneMobileViewModel) {
    switch result {
    case .success(let urls):
        guard let pickedURL = urls.first else { return }
        Task {
            if await viewModel.importLocalModel(from: pickedURL) != nil {
                await viewModel.refreshTelemetry()
            }
        }
    case .failure(let error):
        viewModel.statusError = "Failed to import GGUF model: \(error.localizedDescription)"
        SilicaHaptics.notifyWarning()
    }
}
#endif

private extension View {
    func silicaBox(fill: Color, stroke: Color? = nil, cornerRadius: CGFloat = 8, lineWidth: CGFloat = 1) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        return background(shape.fill(fill))
            .clipShape(shape)
            .overlay {
                if let stroke = stroke { shape.strokeBorder(stroke, lineWidth: lineWidth) }
            }
    }

    func silicaPill(fill: Color, stroke: Color? = nil) -> some View {
        background(fill)
            .clipShape(Capsule())
            .overlay {
                if let stroke = stroke { Capsule().strokeBorder(stroke, lineWidth: 1) }
            }
    }

    func silicaCardSection() -> some View {
        padding(16).frame(maxWidth: .infinity, alignment: .leading).silicaCard()
    }

    func sectionKicker(_ theme: SilicaTheme, tracking: CGFloat = 1.0, color: Color? = nil) -> some View {
        font(SilicaTypography.microMono.weight(.semibold))
            .tracking(tracking)
            .foregroundColor(color ?? theme.textMuted)
    }

    func labelBold(_ theme: SilicaTheme, tracking: CGFloat = 0.8) -> some View {
        font(SilicaTypography.microMono.weight(.bold))
            .tracking(tracking)
            .foregroundColor(theme.euvCyan)
    }
}

@MainActor private func silicaBadge(_ text: String, fg: Color, bg: Color, radius: CGFloat = 5, hPad: CGFloat = 7, vPad: CGFloat = 3, bold: Bool = false) -> some View {
    Text(text)
        .font(SilicaTypography.microMono.weight(bold ? .bold : .semibold))
        .foregroundColor(fg)
        .padding(.horizontal, hPad)
        .padding(.vertical, vPad)
        .background(bg)
        .clipShape(RoundedRectangle(cornerRadius: radius, style: .continuous))
}

@MainActor private func silicaActionButton(_ title: String, theme: SilicaTheme, primary: Bool = true, radius: CGFloat = 8, hPad: CGFloat = 12, expand: Bool = false, disabled: Bool = false, action: @escaping () -> Void) -> some View {
    Button(action: action) {
        Text(title)
            .font(SilicaTypography.captionMono.weight(primary && expand ? .bold : .semibold))
            .foregroundColor(primary ? theme.onAccent : theme.textPrimary)
            .padding(.horizontal, hPad)
            .frame(maxWidth: expand ? .infinity : nil, minHeight: 44)
            .silicaBox(fill: primary ? theme.euvCyan : theme.surfaceWell, stroke: primary ? nil : theme.borderHairline, cornerRadius: radius)
    }
    .disabled(disabled)
    .opacity(disabled && expand ? 0.45 : 1.0)
}

@MainActor private func silicaKpiTile(_ label: String, _ value: String, accent: Color, theme: SilicaTheme, micro: Bool = false) -> some View {
    VStack(alignment: .leading, spacing: micro ? 4 : 6) {
        Text(label).font(micro ? SilicaTypography.microMono : SilicaTypography.caption).foregroundColor(theme.textMuted)
        Text(value).font(SilicaTypography.telemetryValue).foregroundColor(accent)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(14)
    .silicaCard(cornerRadius: 12)
    .accessibilityElement(children: .combine)
}

@MainActor private func silicaProgressBar(fraction: Double, fill: Color, track: Color, height: CGFloat = 8, radius: CGFloat = 4, minWidth: CGFloat = 0) -> some View {
    let clamped = fraction.isFinite ? max(0.0, min(1.0, fraction)) : 0.0
    return GeometryReader { geo in
        ZStack(alignment: .leading) {
            RoundedRectangle(cornerRadius: radius, style: .continuous).fill(track).frame(height: height)
            RoundedRectangle(cornerRadius: radius, style: .continuous).fill(fill).frame(width: max(minWidth, geo.size.width * clamped), height: height)
        }
    }
    .frame(height: height)
}

@MainActor private func silicaErrorBanner(_ message: String, theme: SilicaTheme, compact: Bool = false) -> some View {
    Text(message)
        .font(SilicaTypography.captionMono)
        .foregroundColor(theme.criticalRed)
        .padding(compact ? 10 : 12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .silicaBox(fill: compact ? theme.faultSoft : theme.surface, stroke: compact ? theme.criticalRed.opacity(0.45) : theme.borderHairline, cornerRadius: compact ? 6 : 10)
}

@MainActor private func silicaTrashButton(_ label: String, theme: SilicaTheme, action: @escaping () -> Void) -> some View {
    Button(action: action) {
        Image(systemName: "trash").font(.system(size: 13)).foregroundColor(theme.criticalRed).frame(width: 44, height: 44)
    }
    .accessibilityLabel(label)
}

@MainActor private func silicaSectionLinkRow(_ title: String, link: String, theme: SilicaTheme, action: @escaping () -> Void) -> some View {
    HStack {
        Text(title).sectionKicker(theme)
        Spacer()
        Button(action: action) {
            Text(link).font(SilicaTypography.microMono.weight(.semibold)).foregroundColor(theme.accentCopper).padding(.horizontal, 8).frame(minHeight: 44).contentShape(Rectangle())
        }
    }
}

@MainActor private func silicaLoadButton(viewModel: SandruneMobileViewModel, item: SandruneModelItem, isLoaded: Bool, theme: SilicaTheme, radius: CGFloat = 6, micro: Bool = false) -> some View {
    Button {
        Task {
            if isLoaded { await viewModel.unloadModel() } else { await viewModel.loadModel(item) }
        }
    } label: {
        Text(isLoaded ? "Unload" : "Load")
            .font((micro ? SilicaTypography.microMono : SilicaTypography.captionMono).weight(.semibold))
            .foregroundColor(isLoaded ? theme.textPrimary : theme.onAccent)
            .padding(.horizontal, 12)
            .frame(minHeight: 44)
            .background(isLoaded ? theme.surfaceWell : theme.euvCyan)
            .clipShape(RoundedRectangle(cornerRadius: radius, style: .continuous))
    }
    .disabled(viewModel.isLoadingModel || viewModel.isGenerating)
    .accessibilityLabel("\(isLoaded ? "Unload" : "Load") \(item.name)\(micro ? "" : " \(item.parameterScale)")")
}

private struct SilicaFleetMenu: View {
    @ObservedObject var viewModel: SandruneMobileViewModel
    let theme: SilicaTheme
    var compact: Bool = true
    var onOpenModels: (() -> Void)? = nil
    var onAddMeshPeer: (() -> Void)? = nil

    var body: some View {
        Menu {
            Section(compact ? "On-Device (Apple Silicon Metal)" : "On-Device (Metal)") {
                Button { viewModel.selectMeshPeer(nil) } label: {
                    Label(viewModel.loadedModel.map { "\($0.name) (\($0.quantFormat))" } ?? "On-Device (no GGUF loaded)", systemImage: viewModel.selectedMeshPeerID == nil ? "checkmark.circle.fill" : "cpu")
                }
                if let openModels = onOpenModels {
                    Button(action: openModels) { Label("Manage Local Models...", systemImage: "square.stack.3d.up") }
                }
            }
            Section("Fleet Mesh (LAN & Tailnet)") {
                if viewModel.chatEligibleMeshPeers.isEmpty {
                    Text(compact ? "No LAN/Tailnet peers found yet" : "No peers discovered yet")
                } else {
                    ForEach(viewModel.chatEligibleMeshPeers) { peer in
                        Button { viewModel.selectMeshPeer(peer.id) } label: {
                            Label("\(peer.name) \u{00B7} \(peer.displaySubtitle)", systemImage: viewModel.selectedMeshPeerID == peer.id ? "checkmark.circle.fill" : (peer.isOnline ? "network" : "wifi.slash"))
                        }
                    }
                }
                Button { Task { await viewModel.refreshMeshPeers() } } label: { Label("Refresh Fleet Peers", systemImage: "arrow.clockwise") }
                if let addPeer = onAddMeshPeer {
                    Button(action: addPeer) { Label("Add Tailnet / LAN Host...", systemImage: "plus.circle") }
                }
            }
        } label: {
            HStack(spacing: compact ? 6 : 8) {
                Circle().fill(viewModel.hasActiveInferenceTarget ? theme.roofVerified : theme.slcAmber).frame(width: compact ? 7 : 8, height: compact ? 7 : 8)
                Text(viewModel.activeTargetLabel).font((compact ? SilicaTypography.microMono : SilicaTypography.captionMono).weight(.medium)).foregroundColor(theme.textPrimary).lineLimit(1)
                Image(systemName: "chevron.up.chevron.down").font(.system(size: compact ? 9 : 10, weight: .semibold)).foregroundColor(theme.textMuted)
            }
            .padding(.horizontal, compact ? 10 : 0)
            .padding(.vertical, compact ? 6 : 0)
            .background(compact ? theme.surfaceWell : Color.clear)
            .clipShape(Capsule())
            .overlay {
                if compact { Capsule().strokeBorder(theme.borderHairline, lineWidth: 1) }
            }
        }
        .frame(minHeight: compact ? 44 : nil)
        .accessibilityLabel("Select on-device model or fleet mesh peer")
    }
}

private struct SilicaTwoPaneContainer<Primary: View, Secondary: View>: View {
    let useTwoPane: Bool
    let title: String
    let hideNavBar: Bool
    let secondaryFraction: CGFloat
    let secondaryMin: CGFloat
    let secondaryMax: CGFloat
    var refreshAction: (() async -> Void)? = nil
    @ViewBuilder let primary: () -> Primary
    @ViewBuilder let secondary: () -> Secondary

    var body: some View {
        NavigationStack {
            Group {
                if useTwoPane {
                    GeometryReader { geo in
                        let sideWidth = min(secondaryMax, max(secondaryMin, (geo.size.width - 48) * secondaryFraction))
                        HStack(alignment: .top, spacing: 16) {
                            paneScroll(verticalPadding: 16, content: primary).frame(maxWidth: .infinity)
                            ScrollView { VStack(alignment: .leading, spacing: 16) { secondary() }.padding(.vertical, 16) }.frame(width: sideWidth)
                        }
                        .padding(.horizontal, 16)
                    }
                    .background { SilicaAsciiBackground() }
                } else {
                    paneScroll(verticalPadding: 16) {
                        primary()
                        secondary()
                    }
                    .padding(.horizontal, 16)
                    .background { SilicaAsciiBackground() }
                }
            }
            .navigationTitle(title)
            .modifier(SilicaNavBarVisibilityModifier(hidden: hideNavBar))
        }
    }

    @ViewBuilder
    private func paneScroll<C: View>(verticalPadding: CGFloat, @ViewBuilder content: () -> C) -> some View {
        let base = ScrollView { VStack(alignment: .leading, spacing: 16) { content() }.padding(.vertical, verticalPadding) }
        if let refresh = refreshAction { base.refreshable { await refresh() } } else { base }
    }
}

@MainActor private func labeledField<F: View>(_ label: String, theme: SilicaTheme, @ViewBuilder field: () -> F) -> some View {
    VStack(alignment: .leading, spacing: 6) {
        Text(label).sectionKicker(theme, tracking: 0)
        field().foregroundColor(theme.textPrimary).padding(12).silicaInstrumentWell(cornerRadius: 6)
    }
}

/// Flagship Pale Silica Dunes & Kyanite Photolithography v6.2 native iOS/iPadOS SwiftUI entry point.
public struct SandruneMobileAppView: View {
    @State private var auxiliary: Int?
    @State private var isShowingFileImporter = false
    @State private var isShowingAddPeerSheet = false
    @State private var newPeerAddress = ""
    @State private var newPeerName = ""
    @State private var newPeerToken = ""
    @State private var newPeerError: String?
    private let dockTabs: [SandruneMobileTab] = [.silicon, .chat, .models]
    private let dockLabels = ["Roof", "Chat", "Models", "Code", "Evolve"]
    @StateObject private var viewModel: SandruneMobileViewModel
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.sandruneStream) private var stream
    @Environment(\.sandruneVoiceListening) private var voiceListening

    @MainActor
    public init(viewModel: SandruneMobileViewModel? = nil) {
        self._viewModel = StateObject(wrappedValue: viewModel ?? SandruneMobileViewModel())
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        let active = auxiliary ?? dockTabs.firstIndex(of: viewModel.selectedTab) ?? 0
        GeometryReader { geo in
            let viewport = SilicaViewportClass(width: geo.size.width, height: geo.size.height)
            let shellLayout = viewport.useNavRail ? AnyLayout(HStackLayout(spacing: 0)) : AnyLayout(VStackLayout(spacing: 0))
            shellLayout {
                if viewport.useNavRail {
                    waferNavRail(active: active, compactHeight: viewport.isCompactHeight, theme: theme)
                    Rectangle().fill(theme.borderHairline).frame(width: 1)
                }
                VStack(spacing: 0) {
                    if viewport.useNavRail {
                        wideCommandHeader(active: active, compactHeight: viewport.isCompactHeight, theme: theme)
                        Rectangle().fill(theme.borderHairline).frame(height: 1)
                    }
                    workspaceBody(active: active, viewport: viewport, theme: theme).frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                if !viewport.useNavRail { compactWaferDock(active: active, theme: theme) }
            }
        }
        .background { SilicaAsciiBackground() }
        .foregroundColor(theme.textPrimary)
        .tint(theme.euvCyan)
        .preferredColorScheme(viewModel.appearance.colorScheme)
        #if canImport(UniformTypeIdentifiers)
        .fileImporter(isPresented: $isShowingFileImporter, allowedContentTypes: [.data, .item], allowsMultipleSelection: false) { handleModelImport($0, viewModel: viewModel) }
        #endif
        .task {
            await viewModel.loadPersistedModels()
            await viewModel.refreshTelemetry()
            viewModel.startMeshDiscovery()
        }
        .sheet(isPresented: $isShowingAddPeerSheet) { addPeerSheet(theme: theme) }
    }

    private func addPeerSheet(theme: SilicaTheme) -> some View {
        let trimmedAddress = newPeerAddress.trimmingCharacters(in: .whitespacesAndNewlines)
        return ZStack {
            theme.background.ignoresSafeArea()
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    SandruneBrandMark(theme: theme).frame(width: 24, height: 24)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("03 // ADD FLEET PEER").labelBold(theme)
                        Text("Tailnet or LAN SandRunes Server").font(SilicaTypography.cardTitle).foregroundColor(theme.textPrimary)
                    }
                    Spacer()
                    Button("Cancel") {
                        newPeerError = nil
                        isShowingAddPeerSheet = false
                    }
                    .font(SilicaTypography.captionMono.weight(.semibold))
                    .foregroundColor(theme.textMuted)
                    .frame(minWidth: 44, minHeight: 44)
                }
                Rectangle().fill(theme.borderHairline).frame(height: 1)
                VStack(alignment: .leading, spacing: 12) {
                    labeledField("ENDPOINT ADDRESS", theme: theme) {
                        TextField("100.x.y.z:8080 or sandrunes://pair?...", text: $newPeerAddress)
                            #if os(iOS)
                            .textInputAutocapitalization(.never).autocorrectionDisabled(true).keyboardType(.URL)
                            #endif
                            .font(SilicaTypography.telemetryMono)
                    }
                    labeledField("DISPLAY LABEL", theme: theme) {
                        TextField("Display label (e.g. M4 Air)", text: $newPeerName).font(SilicaTypography.body)
                    }
                    labeledField("BEARER TOKEN (OPTIONAL)", theme: theme) {
                        SecureField("Bearer token (optional)", text: $newPeerToken).font(SilicaTypography.telemetryMono)
                    }
                }
                if let err = newPeerError { silicaErrorBanner(err, theme: theme, compact: true) }
                Text("Only RFC1918 LAN, Tailnet (100.64.0.0/10, *.ts.net), *.local, or loopback endpoints are permitted.")
                    .font(SilicaTypography.caption).foregroundColor(theme.textMuted)
                Spacer()
                silicaActionButton("Save Fleet Peer", theme: theme, expand: true, disabled: trimmedAddress.isEmpty) { savePeer(trimmedAddress) }
            }
            .padding(20)
        }
        .foregroundColor(theme.textPrimary)
        .tint(theme.euvCyan)
        .preferredColorScheme(viewModel.appearance.colorScheme)
    }

    private func savePeer(_ trimmed: String) {
        do {
            if trimmed.lowercased().hasPrefix("sandrunes://") {
                _ = try viewModel.parseAndAddPairingURI(trimmed)
            } else {
                _ = try viewModel.addManualMeshPeer(address: newPeerAddress, name: newPeerName, token: newPeerToken)
            }
            newPeerAddress = ""
            newPeerName = ""
            newPeerToken = ""
            newPeerError = nil
            isShowingAddPeerSheet = false
        } catch {
            newPeerError = error.localizedDescription
        }
    }

    private func openAddPeerSheet() {
        newPeerError = nil
        isShowingAddPeerSheet = true
    }

    private func selectDestination(_ index: Int) {
        SilicaHaptics.selectionChanged()
        auxiliary = index >= dockTabs.count ? index : nil
        if index < dockTabs.count { viewModel.selectedTab = dockTabs[index] }
    }

    private func openTab(_ tab: SandruneMobileTab) {
        SilicaHaptics.selectionChanged()
        auxiliary = nil
        viewModel.selectedTab = tab
    }

    private func cycleAppearance() {
        SilicaHaptics.selectionChanged()
        switch viewModel.appearance {
        case .system: viewModel.appearance = .dark
        case .dark: viewModel.appearance = .light
        case .light: viewModel.appearance = .system
        }
    }

    private var appearanceIconName: String {
        switch viewModel.appearance {
        case .system: return "circle.lefthalf.filled"
        case .dark: return "moon.fill"
        case .light: return "sun.max.fill"
        }
    }

    @ViewBuilder
    private func workspaceBody(active: Int, viewport: SilicaViewportClass, theme: SilicaTheme) -> some View {
        let mode = liveWaveMode(viewModel: viewModel, stream: stream, voiceListening: voiceListening)
        if active == 3 {
            CodeReceiptsWorkspaceView(viewModel: viewModel, viewport: viewport, waveMode: mode, theme: theme, onAddMeshPeer: openAddPeerSheet, onOpenChat: { openTab(.chat) })
        } else if active == 4 {
            EvolveLedgerWorkspaceView(viewModel: viewModel, viewport: viewport, waveMode: mode, theme: theme, onOpenChat: { openTab(.chat) })
        } else {
            switch viewModel.selectedTab {
            case .chat: ChatTabView(viewModel: viewModel, viewport: viewport, onOpenModels: { openTab(.models) }, onAddMeshPeer: openAddPeerSheet)
            case .silicon: SiliconTelemetryTabView(viewModel: viewModel, viewport: viewport, onOpenChat: { openTab(.chat) }, onOpenModels: { openTab(.models) })
            case .models: ModelsSettingsTabView(viewModel: viewModel, viewport: viewport, onRequestImport: { isShowingFileImporter = true }, onConnectMesh: openAddPeerSheet)
            }
        }
    }

    private func waferNavRail(active: Int, compactHeight: Bool, theme: SilicaTheme) -> some View {
        ScrollView(.vertical, showsIndicators: false) {
            VStack(spacing: compactHeight ? 4 : 8) {
                if !compactHeight {
                    VStack(spacing: 4) {
                        ZStack {
                            RoundedRectangle(cornerRadius: 8, style: .continuous).fill(theme.surfaceWell)
                                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(theme.borderHairline, lineWidth: 1))
                            SandruneBrandMark(theme: theme).frame(width: 24, height: 24)
                        }
                        .frame(width: 40, height: 40)
                        Text("SR").labelBold(theme)
                    }
                    .padding(.top, 12).padding(.bottom, 4)
                    .accessibilityElement(children: .ignore).accessibilityLabel("SandRunes by KyaniteLabs")
                    Rectangle().fill(theme.borderHairline).frame(width: 36, height: 1)
                }
                ForEach(dockLabels.indices, id: \.self) { i in
                    let isSelected = (active == i)
                    Button { selectDestination(i) } label: {
                        HStack(spacing: 0) {
                            RoundedRectangle(cornerRadius: 1.5, style: .continuous).fill(isSelected ? theme.euvCyan : Color.clear).frame(width: 3, height: compactHeight ? 24 : 32)
                            VStack(spacing: compactHeight ? 2 : 4) {
                                WaferRune(index: i).stroke(lineWidth: 1.6).frame(width: compactHeight ? 18 : 22, height: compactHeight ? 18 : 22)
                                Text(dockLabels[i]).font(SilicaTypography.microMono.weight(isSelected ? .semibold : .regular)).lineLimit(1).minimumScaleFactor(0.75)
                            }
                            .frame(maxWidth: .infinity).padding(.vertical, compactHeight ? 5 : 8)
                            .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(isSelected ? theme.euvCyanSoft : Color.clear).padding(.horizontal, 5))
                        }
                        .frame(minHeight: compactHeight ? 44 : 54).contentShape(Rectangle())
                    }
                    .foregroundColor(isSelected ? theme.euvCyan : theme.textMuted)
                    .accessibilityLabel(dockLabels[i])
                    .accessibilityAddTraits(isSelected ? .isSelected : [])
                }
                Spacer(minLength: compactHeight ? 4 : 12)
                Rectangle().fill(theme.borderHairline).frame(width: 36, height: 1)
                railUtilityButton(appearanceIconName, viewModel.appearance.displayName, a11y: "Cycle appearance: \(viewModel.appearance.displayName)", compact: compactHeight, theme: theme, action: cycleAppearance)
                railUtilityButton("arrow.clockwise", "Sync", a11y: "Refresh silicon telemetry", compact: compactHeight, theme: theme) {
                    Task { await viewModel.refreshTelemetry() }
                    SilicaHaptics.lightImpact()
                }
                .padding(.bottom, 8)
            }
            .padding(.top, compactHeight ? 6 : 0)
        }
        .frame(width: compactHeight ? 62 : 76)
        .background(theme.surface)
    }

    private func railUtilityButton(_ icon: String, _ label: String, a11y: String, compact: Bool, theme: SilicaTheme, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 2) {
                Image(systemName: icon).font(.system(size: compact ? 14 : 16, weight: .medium))
                Text(label).font(SilicaTypography.microMono).lineLimit(1).minimumScaleFactor(0.75)
            }
            .frame(minWidth: 48, minHeight: 44).padding(.vertical, 4).contentShape(Rectangle())
        }
        .foregroundColor(theme.textSecondary)
        .accessibilityLabel(a11y)
    }

    private func wideCommandHeader(active: Int, compactHeight: Bool, theme: SilicaTheme) -> some View {
        let metrics = viewModel.roofMetrics
        let titles = ["01 // SILICON ROOF", "02 // WORKBENCH CHAT", "03 // LOCAL MODELS", "04 // ROOF RECEIPTS", "05 // EVOLVE LEDGER"]
        let budget = viewModel.lastMemoryBudget
        let totalGiB = Double(budget?.estimatedTotalBytes ?? 0) / gibBytes
        let limitGiB = Double(budget?.effectiveLimitBytes ?? 0) / gibBytes
        return HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 1) {
                Text(titles[max(0, min(active, titles.count - 1))]).font(SilicaTypography.captionMono.weight(.bold)).tracking(0.8).foregroundColor(theme.euvCyan).lineLimit(1).minimumScaleFactor(0.8)
                Text("SANDRUNES by KyaniteLabs \u{00B7} \(metrics.deviceName)").font(SilicaTypography.microMono).foregroundColor(theme.textMuted).lineLimit(1).minimumScaleFactor(0.8)
            }
            .frame(maxWidth: 230, alignment: .leading)
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    SilicaFleetMenu(viewModel: viewModel, theme: theme, compact: true, onOpenModels: { openTab(.models) }, onAddMeshPeer: openAddPeerSheet)
                    HStack(spacing: 6) {
                        Text(formatOptional(metrics.roofPercent, "%.1f%%", fallback: "--%")).foregroundColor(theme.euvCyan)
                        Text(formatOptional(metrics.bandwidthGBs, "%.1f GB/s", fallback: "-- GB/s")).foregroundColor(theme.textSecondary)
                        Text(metrics.memoryPathBadge)
                            .foregroundColor(metrics.isSLCCacheAssisted ? theme.slcBadgeText : theme.roofVerified)
                            .padding(.horizontal, 5).padding(.vertical, 1)
                            .silicaPill(fill: (metrics.isSLCCacheAssisted ? theme.slcAmber : theme.roofVerified).opacity(0.16))
                    }
                    .font(SilicaTypography.microMono.weight(.semibold))
                    .padding(.horizontal, 10).padding(.vertical, 6)
                    .silicaPill(fill: theme.surfaceWell, stroke: theme.borderHairline)
                    if let tps = viewModel.lastTokensPerSecond {
                        Text(String(format: "%.1f t/s", tps)).font(SilicaTypography.microMono.weight(.semibold)).foregroundColor(theme.roofVerified)
                            .padding(.horizontal, 8).padding(.vertical, 6).silicaPill(fill: theme.roofOkSoft)
                    }
                    if limitGiB > 0 {
                        Text(String(format: "%.1f/%.1f GiB", totalGiB, limitGiB)).font(SilicaTypography.microMono)
                            .foregroundColor((budget?.fitsInBudget ?? true) ? theme.textSecondary : theme.criticalRed)
                            .padding(.horizontal, 8).padding(.vertical, 6).silicaPill(fill: theme.surfaceWell)
                    }
                }
            }
            if active == 1 && !viewModel.messages.isEmpty {
                Button("Clear") { viewModel.clearConversation() }
                    .font(SilicaTypography.captionMono.weight(.semibold)).foregroundColor(theme.euvCyan)
                    .frame(minWidth: 44, minHeight: 44)
                    .disabled(viewModel.isGenerating || viewModel.isLoadingModel)
                    .accessibilityLabel("Clear conversation")
            }
        }
        .padding(.horizontal, 14).padding(.vertical, compactHeight ? 4 : 8).frame(minHeight: 44).background(theme.surface)
    }

    private func compactWaferDock(active: Int, theme: SilicaTheme) -> some View {
        HStack(spacing: 0) {
            ForEach(dockLabels.indices, id: \.self) { i in
                Button { selectDestination(i) } label: {
                    VStack(spacing: 5) {
                        WaferRune(index: i).stroke(lineWidth: 1.6).frame(width: 24, height: 24)
                        Text(dockLabels[i]).font(SilicaTypography.microMono).lineLimit(1).minimumScaleFactor(0.75)
                        Rectangle().fill(active == i ? theme.euvCyan : Color.clear).frame(width: 32, height: 3)
                    }
                    .padding(.top, 8).frame(maxWidth: .infinity).contentShape(Rectangle())
                }
                .foregroundColor(active == i ? theme.euvCyan : theme.textMuted)
                .accessibilityAddTraits(active == i ? .isSelected : [])
            }
        }
        .background(theme.surface)
    }
}

/// Custom S-rune reticle brand mark matching sandrunes-site SVG.
private struct SandruneBrandMark: View {
    let theme: SilicaTheme

    var body: some View {
        Canvas { ctx, size in
            let u = min(size.width, size.height) / 24.0
            let ox = (size.width - u * 24.0) * 0.5
            let oy = (size.height - u * 24.0) * 0.5
            func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: ox + x * u, y: oy + y * u) }
            func trace(_ coords: [(CGFloat, CGFloat)]) -> Path {
                var p = Path()
                if let first = coords.first {
                    p.move(to: pt(first.0, first.1))
                    for (x, y) in coords.dropFirst() { p.addLine(to: pt(x, y)) }
                }
                return p
            }
            let corners: [[(CGFloat, CGFloat)]] = [
                [(2, 7), (2, 2), (7, 2)], [(17, 2), (22, 2), (22, 7)],
                [(22, 17), (22, 22), (17, 22)], [(7, 22), (2, 22), (2, 17)],
            ]
            for seg in corners { ctx.stroke(trace(seg), with: .color(theme.euvCyan), lineWidth: max(1.3, 1.6 * u)) }
            let sCoords: [(CGFloat, CGFloat)] = [(18, 6), (8, 6), (6, 8), (6, 11), (8, 12), (16, 12), (18, 13), (18, 16), (16, 18), (6, 18)]
            ctx.stroke(trace(sCoords), with: .color(theme.duneOchre), style: StrokeStyle(lineWidth: max(1.6, 2.0 * u), lineCap: .square, lineJoin: .miter))
            let r = max(1.3, 1.6 * u)
            for (vx, vy, color) in [(CGFloat(18), CGFloat(6), theme.accentCopper), (CGFloat(6), CGFloat(18), theme.roofVerified)] {
                let p = pt(vx, vy)
                ctx.fill(Path(ellipseIn: CGRect(x: p.x - r, y: p.y - r, width: r * 2, height: r * 2)), with: .color(color))
            }
        }
        .accessibilityHidden(true)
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
            path.move(to: CGPoint(x: CGFloat(line[0]) * unit, y: CGFloat(line[1]) * unit))
            for i in stride(from: 2, to: line.count, by: 2) {
                path.addLine(to: CGPoint(x: CGFloat(line[i]) * unit, y: CGFloat(line[i + 1]) * unit))
            }
        }
        return path
    }
}

/// On-device Metal inference chat view.
public struct ChatTabView: View {
    @Environment(\.sandruneDictation) private var dictate
    @Environment(\.sandruneStream) private var stream
    @Environment(\.sandruneVoiceListening) private var voiceListening
    @ObservedObject var viewModel: SandruneMobileViewModel
    @Environment(\.colorScheme) private var colorScheme
    private let viewport: SilicaViewportClass
    private let onOpenModels: (() -> Void)?
    private let onAddMeshPeer: (() -> Void)?
    private let starterPrompts = [
        "Explain Apple Silicon Metal memory bandwidth limits and how quantization reduces DRAM traffic.",
        "Compare KV-cache memory growth at 4k vs 32k context under Jetsam headroom.",
        "Outline a race-free async Swift actor pattern for streaming token generation."
    ]

    public init(viewModel: SandruneMobileViewModel, viewport: SilicaViewportClass = SilicaViewportClass(width: 390, height: 844), onOpenModels: (() -> Void)? = nil, onAddMeshPeer: (() -> Void)? = nil) {
        self.viewModel = viewModel
        self.viewport = viewport
        self.onOpenModels = onOpenModels
        self.onAddMeshPeer = onAddMeshPeer
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        NavigationStack {
            GeometryReader { geo in
                let sidecarWidth = min(440, max(320, geo.size.width * 0.39))
                HStack(spacing: 0) {
                    chatColumn(theme: theme, showInlineStrip: !viewport.useNavRail, constrainReadWidth: viewport.useNavRail)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    if viewport.useTwoPane {
                        Rectangle().fill(theme.borderHairline).frame(width: 1)
                        chatSiliconSidecar(theme: theme).frame(width: sidecarWidth).frame(maxHeight: .infinity).background(theme.surfaceWell.opacity(0.65))
                    }
                }
            }
            .background { SilicaAsciiBackground() }
            .navigationTitle("SandRunes")
            .onDisappear { viewModel.beforeSend?() }
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    if !viewport.useNavRail && !viewModel.messages.isEmpty {
                        Button("Clear") { viewModel.clearConversation() }
                            .font(SilicaTypography.captionMono).foregroundColor(theme.accentCopper)
                            .disabled(viewModel.isGenerating || viewModel.isLoadingModel)
                            .accessibilityLabel("Clear conversation")
                    }
                }
            }
            .modifier(SilicaNavBarVisibilityModifier(hidden: viewport.useNavRail))
        }
    }

    private func chatColumn(theme: SilicaTheme, showInlineStrip: Bool, constrainReadWidth: Bool) -> some View {
        VStack(spacing: 0) {
            if showInlineStrip { telemetryStrip(theme: theme) }
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 12) {
                        if viewModel.messages.isEmpty {
                            emptyConversationCard(theme: theme)
                        } else {
                            ForEach(viewModel.messages) { msg in messageBubble(msg, theme: theme).id(msg.id) }
                        }
                    }
                    .frame(maxWidth: constrainReadWidth ? 740 : .infinity, alignment: .leading)
                    .padding(16).frame(maxWidth: .infinity)
                }
                .onChange(of: viewModel.messages.count) { _ in
                    if let lastID = viewModel.messages.last?.id { proxy.scrollTo(lastID, anchor: .bottom) }
                }
            }
            Divider().overlay(theme.borderHairline)
            if viewModel.isGenerating { StreamingOutput(theme: theme).padding(.horizontal, 16).padding(.top, 8) }
            if let error = viewModel.statusError {
                Text(error).font(SilicaTypography.captionMono).foregroundColor(theme.criticalRed).padding(.horizontal, 16).padding(.top, 6)
            }
            composerBar(theme: theme, constrainReadWidth: constrainReadWidth)
        }
    }

    private func chatSiliconSidecar(theme: SilicaTheme) -> some View {
        let metrics = viewModel.roofMetrics
        let waveMode = liveWaveMode(viewModel: viewModel, stream: stream, voiceListening: voiceListening)
        return ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text("LIVE SILICON TELEMETRY").sectionKicker(theme)
                    Spacer()
                    Text(metrics.thermalLevel.label).font(SilicaTypography.microMono).foregroundColor(metrics.thermalLevel == .nominal ? theme.roofVerified : theme.slcAmber)
                }
                SiliconRoofGaugeView(metrics: metrics, waveMode: waveMode, stageHeight: 204)
                MemoryRail(viewModel: viewModel, theme: theme).padding(14).silicaCard(cornerRadius: 12)
                RoofReceipt(kernel: metrics.kernelName, percent: metrics.roofPercent, assisted: metrics.isSLCCacheAssisted, theme: theme)
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous)).silicaHairlineBorder(cornerRadius: 10)
                quickModelDeckCard(theme: theme)
            }
            .padding(16)
        }
    }

    private func quickModelDeckCard(theme: SilicaTheme) -> some View {
        let previewModels = Array(viewModel.models.prefix(4))
        return VStack(alignment: .leading, spacing: 10) {
            silicaSectionLinkRow("LOCAL MODEL SWITCHER", link: "All Models", theme: theme) {
                if let open = onOpenModels { open() } else { viewModel.selectedTab = .models }
                SilicaHaptics.selectionChanged()
            }
            if previewModels.isEmpty {
                Text("No local GGUF models staged yet. Open Models to import a local file.").font(SilicaTypography.caption).foregroundColor(theme.textSecondary)
            } else {
                ForEach(previewModels) { item in
                    let isLoaded = (viewModel.loadedModelID == item.id)
                    HStack(spacing: 8) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("\(item.name) \u{00B7} \(item.parameterScale)").font(SilicaTypography.captionMono.weight(.semibold)).foregroundColor(isLoaded ? theme.euvCyan : theme.textPrimary).lineLimit(1)
                            Text(String(format: "%@ \u{00B7} %.1f GiB", item.quantFormat, item.sizeGiB)).font(SilicaTypography.microMono).foregroundColor(theme.textMuted)
                        }
                        Spacer()
                        if item.fileURL != nil && !isLoaded {
                            silicaTrashButton("Delete \(item.name)", theme: theme) { viewModel.deleteImportedModel(item) }
                        }
                        silicaLoadButton(viewModel: viewModel, item: item, isLoaded: isLoaded, theme: theme, radius: 7, micro: true)
                    }
                    if item.id != previewModels.last?.id { Divider().overlay(theme.borderHairline) }
                }
            }
        }
        .padding(14).silicaCard(cornerRadius: 12)
    }

    private func telemetryStrip(theme: SilicaTheme) -> some View {
        let metrics = viewModel.roofMetrics
        return HStack(spacing: 10) {
            SilicaFleetMenu(viewModel: viewModel, theme: theme, compact: false, onAddMeshPeer: onAddMeshPeer)
            Spacer()
            if let tps = viewModel.lastTokensPerSecond {
                Text(String(format: "%.1f t/s", tps)).font(SilicaTypography.captionMono).foregroundColor(theme.accentCopper)
            }
            Text(viewModel.selectedMeshPeer?.transport.badgeText ?? metrics.memoryPathBadge)
                .font(SilicaTypography.microMono.weight(.semibold))
                .foregroundColor(metrics.isSLCCacheAssisted ? theme.slcBadgeText : theme.roofVerified)
                .padding(.horizontal, 6).padding(.vertical, 2)
                .silicaPill(fill: (metrics.isSLCCacheAssisted ? theme.slcAmber : theme.roofVerified).opacity(0.15))
        }
        .padding(.horizontal, 16).padding(.vertical, 10)
        .background(theme.surface)
        .overlay(Rectangle().frame(height: 1).foregroundColor(theme.borderHairline), alignment: .bottom)
    }

    private func emptyConversationCard(theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(viewModel.selectedMeshPeer != nil ? "FLEET MESH INFERENCE" : "LOCAL METAL INFERENCE").sectionKicker(theme)
            Text(viewModel.selectedMeshPeer.map { "Connected to \($0.name) (\($0.transport.badgeText)). Ready for prompts." }
                ?? (viewModel.loadedModel != nil ? "Ready for prompts." : "Load a local GGUF model or pick a Fleet Mesh peer above."))
                .font(SilicaTypography.cardTitle).foregroundColor(theme.textPrimary)
            Text(viewModel.selectedMeshPeer != nil
                ? "Streaming inference from your LAN/Tailnet SandRunes fleet peer with zero on-device model memory."
                : "Inference runs directly on Apple Silicon via Metal with Jetsam memory headroom enforcement, or seamlessly offloads to any SandRunes peer on your LAN/Tailnet.")
                .font(SilicaTypography.body).foregroundColor(theme.textSecondary)
            if !viewModel.hasActiveInferenceTarget {
                HStack(spacing: 10) {
                    silicaActionButton("Open Models", theme: theme, radius: 10, hPad: 14) {
                        if let open = onOpenModels { open() } else { viewModel.selectedTab = .models }
                        SilicaHaptics.selectionChanged()
                    }
                    .accessibilityHint("Switch to Models tab to select a local GGUF model")
                    if let addPeer = onAddMeshPeer {
                        silicaActionButton("Connect to Fleet Mesh", theme: theme, primary: false, radius: 10, hPad: 14) {
                            addPeer()
                            SilicaHaptics.selectionChanged()
                        }
                        .accessibilityLabel("Connect to Fleet Mesh")
                    }
                }
                .padding(.top, 2)
            } else {
                VStack(alignment: .leading, spacing: 8) {
                    Text("DRAFT STARTERS (POPULATES INPUT ONLY)").font(SilicaTypography.microMono).foregroundColor(theme.textMuted)
                    ForEach(starterPrompts, id: \.self) { starter in
                        Button {
                            viewModel.promptDraft = starter
                            SilicaHaptics.selectionChanged()
                        } label: {
                            HStack(spacing: 8) {
                                Image(systemName: "arrow.turn.down.right").font(.system(size: 11, weight: .semibold)).foregroundColor(theme.accentCopper)
                                Text(starter).font(SilicaTypography.caption).foregroundColor(theme.textPrimary).multilineTextAlignment(.leading)
                                Spacer(minLength: 0)
                            }
                            .padding(.horizontal, 12).padding(.vertical, 10).frame(minHeight: 44)
                            .silicaBox(fill: theme.surfaceWell, stroke: theme.borderHairline, cornerRadius: 10)
                        }
                        .accessibilityLabel("Insert starter prompt: \(starter)")
                    }
                }
                .padding(.top, 4)
            }
        }
        .padding(18).frame(maxWidth: .infinity, alignment: .leading).silicaCard()
    }

    private func messageBubble(_ msg: SandruneChatMessage, theme: SilicaTheme) -> some View {
        HStack {
            if msg.role == .user { Spacer(minLength: 32) }
            VStack(alignment: .leading, spacing: 6) {
                if msg.role == .assistant {
                    AgentOutput(content: msg.content, theme: theme)
                } else {
                    Text(msg.content).font(SilicaTypography.body).foregroundColor(msg.role == .system ? theme.criticalRed : theme.textPrimary)
                }
                if let tps = msg.tokensPerSecond {
                    Text(String(format: "%.1f t/s \u{00B7} %@", tps, msg.sourceLabel ?? "Metal")).font(SilicaTypography.microMono).foregroundColor(theme.textMuted)
                }
            }
            .padding(12)
            .silicaBox(fill: msg.role == .user ? theme.euvCyanSoft : theme.surface, stroke: msg.role == .user ? theme.euvCyan.opacity(0.45) : theme.borderHairline, cornerRadius: 12)
            if msg.role != .user { Spacer(minLength: 32) }
        }
        .accessibilityElement(children: .contain)
    }

    private func composerBar(theme: SilicaTheme, constrainReadWidth: Bool) -> some View {
        HStack(spacing: 10) {
            if let dictate = dictate {
                Button { dictate($viewModel.promptDraft) } label: {
                    Image(systemName: voiceListening ? "stop.circle.fill" : "mic").frame(width: 44, height: 44)
                }
                .accessibilityLabel(voiceListening ? "Stop dictation" : "Dictate locally")
                .disabled(viewModel.isGenerating || viewModel.isLoadingModel)
            }
            TextField(viewModel.selectedMeshPeer.map { "Ask \($0.name)..." } ?? "Ask local model...", text: $viewModel.promptDraft, axis: .vertical)
                .lineLimit(1...4).font(SilicaTypography.body)
                .padding(.horizontal, 12).padding(.vertical, 10)
                .silicaInstrumentWell(cornerRadius: 12)
                .accessibilityLabel("Prompt input")
            if viewModel.isGenerating {
                Button {
                    viewModel.cancelGeneration()
                    SilicaHaptics.lightImpact()
                } label: {
                    Text("Stop").font(SilicaTypography.captionMono.weight(.bold)).foregroundColor(theme.onAccent).padding(.horizontal, 14).frame(minWidth: 58, minHeight: 44)
                }
                .background(theme.criticalRed).clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .accessibilityLabel("Stop generation")
            } else {
                Button { viewModel.startSendPrompt() } label: {
                    Image(systemName: "arrow.up").font(.system(size: 16, weight: .semibold)).foregroundColor(theme.onAccent).frame(width: 44, height: 44)
                }
                .background(theme.euvCyan).clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .disabled(viewModel.isLoadingModel || viewModel.promptDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .accessibilityLabel("Send prompt")
            }
        }
        .frame(maxWidth: constrainReadWidth ? 740 : .infinity)
        .padding(.horizontal, 16).padding(.vertical, 10).frame(maxWidth: .infinity).background(theme.surface)
    }
}

/// Silicon Telemetry Command Deck.
public struct SiliconTelemetryTabView: View {
    @Environment(\.sandruneStream) private var stream
    @Environment(\.sandruneVoiceListening) private var voiceListening
    @ObservedObject var viewModel: SandruneMobileViewModel
    @Environment(\.colorScheme) private var colorScheme
    private let viewport: SilicaViewportClass
    private let onOpenChat: (() -> Void)?
    private let onOpenModels: (() -> Void)?

    public init(viewModel: SandruneMobileViewModel, viewport: SilicaViewportClass = SilicaViewportClass(width: 390, height: 844), onOpenChat: (() -> Void)? = nil, onOpenModels: (() -> Void)? = nil) {
        self.viewModel = viewModel
        self.viewport = viewport
        self.onOpenChat = onOpenChat
        self.onOpenModels = onOpenModels
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        let metrics = viewModel.roofMetrics
        let waveMode = liveWaveMode(viewModel: viewModel, stream: stream, voiceListening: voiceListening)
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    VStack(spacing: 0) {
                        SiliconRoofGaugeView(metrics: metrics, waveMode: waveMode, stageHeight: viewport.heroStageHeight)
                        hardwareTelemetryStrip(metrics: metrics, columns: viewport.useTwoPane ? 4 : 2, theme: theme)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(theme.borderHairline, lineWidth: 1))
                    if viewport.useTwoPane {
                        HStack(alignment: .top, spacing: 16) {
                            VStack(alignment: .leading, spacing: 16) {
                                if viewModel.kernelRecords.count > 1 { kernelSelector(theme: theme) }
                                kernelReceiptsLedgerCard(theme: theme)
                                editorialAnalysisCard(metrics: metrics, wide: viewport.isLandscapeTablet, theme: theme)
                                SilicaMonolithStrip(waveMode: waveMode, theme: theme)
                                Text(footNoteCopy).font(SilicaTypography.caption).foregroundColor(theme.textMuted).padding(.horizontal, 4)
                            }
                            .frame(maxWidth: .infinity)
                            VStack(alignment: .leading, spacing: 16) {
                                VStack(alignment: .leading, spacing: 8) {
                                    Text("JETSAM MEMORY & THROUGHPUT").sectionKicker(theme)
                                    MemoryRail(viewModel: viewModel, theme: theme)
                                }.silicaCardSection()
                                telemetryMarginsGrid(metrics: metrics, theme: theme)
                                fleetPlannerCard(theme: theme)
                                liveOutputMonitorCard(theme: theme)
                                activeModelSummaryCard(theme: theme)
                            }
                            .frame(width: viewport.isLandscapeTablet ? 410 : 330)
                        }
                    } else {
                        MemoryRail(viewModel: viewModel, theme: theme).padding(14).silicaCard(cornerRadius: 12)
                        if viewModel.isGenerating { StreamingOutput(theme: theme) }
                        if let last = viewModel.messages.last, last.role == .assistant { AgentOutput(content: last.content, theme: theme).id(last.id) }
                        RoofReceipt(kernel: metrics.kernelName, percent: metrics.roofPercent, assisted: metrics.isSLCCacheAssisted, theme: theme)
                            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous)).silicaHairlineBorder(cornerRadius: 10)
                        if viewModel.kernelRecords.count > 1 { kernelSelector(theme: theme) }
                        telemetryMarginsGrid(metrics: metrics, theme: theme)
                        fleetPlannerCard(theme: theme)
                        editorialAnalysisCard(metrics: metrics, wide: false, theme: theme)
                        SilicaMonolithStrip(waveMode: waveMode, theme: theme)
                        Text(footNoteCopy).font(SilicaTypography.caption).foregroundColor(theme.textMuted).padding(.horizontal, 4)
                    }
                }
                .padding(16)
            }
            .background { SilicaAsciiBackground() }
            .navigationTitle("Roof")
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    if !viewport.useNavRail {
                        Button {
                            Task { await viewModel.refreshTelemetry() }
                            SilicaHaptics.lightImpact()
                        } label: { Image(systemName: "arrow.clockwise") }
                        .accessibilityLabel("Refresh silicon telemetry")
                    }
                }
            }
            .modifier(SilicaNavBarVisibilityModifier(hidden: viewport.useNavRail))
        }
    }

    private func hardwareTelemetryStrip(metrics: SiliconRoofMetrics, columns: Int, theme: SilicaTheme) -> some View {
        let cells: [(String, String, Color)] = [
            ("DEVICE", metrics.deviceName, theme.sandGold),
            ("KERNEL", "\(metrics.kernelName) \u{00B7} \(metrics.backendLabel)", theme.accentCopper),
            ("BANDWIDTH", formatOptional(metrics.bandwidthGBs, "%.1f GB/s", fallback: "Pending"), theme.roofVerified),
            ("STATUS", "\(metrics.memoryPathBadge) \u{00B7} \(metrics.tokensPerSecond.map { String(format: "%.1f t/s", $0) } ?? metrics.verdict.rawValue)", theme.euvCyan),
        ]
        return LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 1), count: max(1, columns)), spacing: 1) {
            ForEach(cells, id: \.0) { kicker, value, highlight in
                VStack(alignment: .leading, spacing: 3) {
                    Text(kicker).sectionKicker(theme, tracking: 0.8)
                    Text(value).font(SilicaTypography.captionMono.weight(.semibold)).foregroundColor(highlight).lineLimit(1).minimumScaleFactor(0.75)
                }
                .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 12).padding(.vertical, 10)
                .background(theme.surfaceHi).accessibilityElement(children: .combine)
            }
        }
        .background(theme.borderHairline)
        .overlay(alignment: .top) { Rectangle().fill(theme.borderHairline).frame(height: 1) }
    }

    private func kernelReceiptsLedgerCard(theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("LOCAL ROOF RECEIPTS").sectionKicker(theme)
                Spacer()
                Text("\(viewModel.kernelRecords.count) kernels").font(SilicaTypography.microMono).foregroundColor(theme.textSecondary)
            }
            if viewModel.kernelRecords.isEmpty {
                Text("No kernel telemetry records collected yet. Tap Sync to refresh.").font(SilicaTypography.caption).foregroundColor(theme.textSecondary)
            } else {
                ForEach(Array(viewModel.kernelRecords.enumerated()), id: \.element.id) { idx, rec in
                    let isSelected = (idx == viewModel.selectedKernelIndex)
                    let bwDesc = formatOptional(rec.bandwidthGBs, "%.1f GB/s", fallback: "bandwidth pending")
                    let pctDesc = rec.isSLCCacheAssisted ? "SLC cache assisted" : formatOptional(rec.roofPercent, "%.1f percent", fallback: "roof unavailable")
                    Button { viewModel.selectKernel(index: idx) } label: {
                        HStack(spacing: 12) {
                            Text(verbatim: "sr.roof(\"\(rec.kernelName)\")").font(SilicaTypography.captionMono.weight(isSelected ? .semibold : .regular)).foregroundColor(isSelected ? theme.euvCyan : theme.textPrimary)
                            Spacer()
                            Text(formatOptional(rec.bandwidthGBs, "%.1f GB/s", fallback: "-- GB/s")).font(SilicaTypography.captionMono).foregroundColor(theme.textSecondary)
                            Text(rec.isSLCCacheAssisted ? "*SLC" : formatOptional(rec.roofPercent, "%.1f%%", fallback: "Unavailable"))
                                .font(SilicaTypography.captionMono.weight(.semibold)).foregroundColor(rec.isSLCCacheAssisted ? theme.slcBadgeText : theme.roofVerified)
                                .frame(minWidth: 58, alignment: .trailing)
                        }
                        .padding(.horizontal, 12).padding(.vertical, 10).frame(minHeight: 44)
                        .silicaBox(fill: isSelected ? theme.euvCyanSoft : theme.surfaceWell, stroke: isSelected ? theme.euvCyan.opacity(0.6) : theme.borderHairline)
                    }
                    .accessibilityLabel("Kernel \(rec.kernelName), \(bwDesc), \(pctDesc)")
                    .accessibilityAddTraits(isSelected ? .isSelected : [])
                }
            }
        }
        .silicaCardSection()
    }

    private func fleetPlannerCard(theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("03B // FLEET PLANNER & FAILOVER DRILL").labelBold(theme)
            HStack(spacing: 8) {
                silicaActionButton("Plan Fleet", theme: theme, radius: 6) {
                    viewModel.evaluateFleetPlan()
                    SilicaHaptics.selectionChanged()
                }
                .accessibilityLabel("Plan heterogeneous fleet execution")
                silicaActionButton("Unplug Drill", theme: theme, primary: false, radius: 6) {
                    viewModel.runFleetFailoverDrill()
                    SilicaHaptics.lightImpact()
                }
                .accessibilityLabel("Run deterministic unplug failover drill")
            }
            if let plan = viewModel.fleetPlan {
                HStack(spacing: 8) {
                    silicaBadge(plan.executionMode.uppercased(), fg: theme.euvCyan, bg: theme.euvCyanSoft)
                    silicaBadge(plan.tensorParallelAllowed ? "TP >=40G: OK" : "TP >=40G: BLOCKED", fg: plan.tensorParallelAllowed ? theme.roofVerified : theme.slcAmber, bg: theme.surfaceWell)
                    if plan.isDemoCluster { Text("DEMO").font(SilicaTypography.microMono).foregroundColor(theme.textMuted) }
                }
                Text(String(format: "%.1f GiB \u{00B7} %d peer(s) \u{00B7} %@", plan.weightsGiB, plan.peerCount, plan.placementSummary)).font(SilicaTypography.captionMono).foregroundColor(theme.textSecondary)
            } else {
                Text("Plan route/split/TP across LAN & Tailnet peers (TP strictly gated at >=40 Gbps) and verify deterministic unplug recovery.").font(SilicaTypography.caption).foregroundColor(theme.textSecondary)
            }
            if let drill = viewModel.failoverDrill {
                let ok = drill.outcome == "RECOVERED"
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(drill.outcome).font(SilicaTypography.microMono.weight(.bold)).foregroundColor(ok ? theme.roofVerified : theme.criticalRed)
                        Spacer()
                        Text(String(format: "%@ -> %@ \u{00B7} dup %d", drill.modeBefore, drill.modeAfter, drill.duplicateReplies)).font(SilicaTypography.microMono).foregroundColor(theme.textMuted)
                    }
                    Text("Dropped: \(drill.droppedPeerName) \u{00B7} \(drill.fsmTrail)").font(SilicaTypography.microMono).foregroundColor(theme.textSecondary)
                }
                .padding(10).silicaBox(fill: theme.surfaceWell, stroke: theme.borderHairline)
            }
        }
        .silicaCardSection()
    }

    private func liveOutputMonitorCard(theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            SilicaAsciiHeaderRail(title: "Live Stream", rightTag: "SSE")
            silicaSectionLinkRow("LIVE STREAM & TRACE MONITOR", link: "Open Chat", theme: theme) {
                if let open = onOpenChat { open() } else { viewModel.selectedTab = .chat }
                SilicaHaptics.selectionChanged()
            }
            if viewModel.isGenerating {
                StreamingOutput(theme: theme)
            } else if let last = viewModel.messages.last(where: { $0.role == .assistant }) {
                AgentOutput(content: last.content, theme: theme).id(last.id)
                if let tps = last.tokensPerSecond {
                    Text(String(format: "Last turn \u{00B7} %.1f t/s", tps)).font(SilicaTypography.microMono).foregroundColor(theme.roofVerified)
                }
            } else {
                Text("No local turns recorded yet. Open Chat to stream tokens and inspect reasoning traces alongside live roof telemetry.").font(SilicaTypography.caption).foregroundColor(theme.textSecondary)
            }
        }
        .silicaCardSection()
    }

    private func activeModelSummaryCard(theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            SilicaAsciiHeaderRail(title: "Active Model", rightTag: "GGUF")
            silicaSectionLinkRow("LOADED MODEL", link: "Manage Models", theme: theme) {
                if let open = onOpenModels { open() } else { viewModel.selectedTab = .models }
                SilicaHaptics.selectionChanged()
            }
            if let loaded = viewModel.loadedModel {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("\(loaded.name) \u{00B7} \(loaded.parameterScale)").font(SilicaTypography.cardTitle).foregroundColor(theme.textPrimary)
                        Text(String(format: "%@ \u{00B7} %.1f GiB \u{00B7} ctx %d", loaded.quantFormat, loaded.sizeGiB, viewModel.contextSize)).font(SilicaTypography.captionMono).foregroundColor(theme.textMuted)
                    }
                    Spacer()
                    silicaLoadButton(viewModel: viewModel, item: loaded, isLoaded: true, theme: theme, radius: 8)
                }
            } else {
                Text("No local GGUF loaded. Select or import a model in Models to begin Metal inference.").font(SilicaTypography.caption).foregroundColor(theme.textSecondary)
            }
        }
        .silicaCardSection()
    }

    private func kernelSelector(theme: SilicaTheme) -> some View {
        HStack(spacing: 4) {
            ForEach(Array(viewModel.kernelRecords.enumerated()), id: \.element.id) { idx, record in
                let isSelected = (idx == viewModel.selectedKernelIndex)
                Button { viewModel.selectKernel(index: idx) } label: {
                    Text(record.kernelName).font(SilicaTypography.captionMono.weight(isSelected ? .semibold : .regular))
                        .foregroundColor(isSelected ? theme.textPrimary : theme.textMuted)
                        .frame(maxWidth: .infinity, minHeight: 44)
                        .background(isSelected ? theme.surface : Color.clear)
                        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                }
                .accessibilityAddTraits(isSelected ? .isSelected : [])
                .accessibilityLabel("Kernel \(record.kernelName)")
            }
        }
        .padding(4).silicaInstrumentWell(cornerRadius: 12)
    }

    private func telemetryMarginsGrid(metrics: SiliconRoofMetrics, theme: SilicaTheme) -> some View {
        let floorText = formatOptional(metrics.marginAboveFloor, "%+.1f pt")
        let goalText = metrics.marginToGoal.map { String(format: "%.1f pt", max(0.0, $0)) } ?? "--"
        let memText = viewModel.availableBytes > 0 ? String(format: "%.2f GiB", Double(viewModel.availableBytes) / gibBytes) : "Pending"
        return LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
            silicaKpiTile("Above 99.0% floor", floorText, accent: (metrics.marginAboveFloor ?? -1) >= 0 ? theme.roofVerified : theme.accentCopper, theme: theme)
            silicaKpiTile("To 99.9% goal", goalText, accent: theme.textPrimary, theme: theme)
            silicaKpiTile("Jetsam budget", memText, accent: theme.textPrimary, theme: theme)
            silicaKpiTile("Thermal state", metrics.thermalLevel.label, accent: metrics.thermalLevel == .nominal ? theme.roofVerified : theme.slcAmber, theme: theme)
        }
    }

    private func editorialAnalysisCard(metrics: SiliconRoofMetrics, wide: Bool, theme: SilicaTheme) -> some View {
        let floorText = formatOptional(metrics.marginAboveFloor, "%+.1f pt")
        let goalText = metrics.marginToGoal.map { String(format: "%.1f pt", max(0.0, $0)) } ?? "--"
        let narrative = VStack(alignment: .leading, spacing: 8) {
            Text("KERNEL ANALYSIS").sectionKicker(theme)
            Text(analysisHeadline(metrics: metrics)).font(wide ? SilicaTypography.displayReading : SilicaTypography.sectionHeader).foregroundColor(theme.textPrimary)
            Text(analysisBody(metrics: metrics)).font(SilicaTypography.body).foregroundColor(theme.textSecondary)
        }
        return Group {
            if wide {
                HStack(alignment: .center, spacing: 18) {
                    narrative.frame(maxWidth: .infinity, alignment: .leading)
                    Rectangle().fill(theme.borderHairline).frame(width: 1, height: 84)
                    VStack(alignment: .leading, spacing: 10) {
                        marginCallout("Above floor", floorText, (metrics.marginAboveFloor ?? -1) >= 0 ? theme.roofVerified : theme.accentCopper, theme: theme)
                        marginCallout("To 99.9% goal", goalText, theme.accentCopper, theme: theme)
                    }
                    .frame(minWidth: 112, alignment: .leading)
                }
            } else {
                narrative.frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(18).silicaCard()
    }

    private func marginCallout(_ title: String, _ value: String, _ color: Color, theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(SilicaTypography.microMono).foregroundColor(theme.textMuted)
            Text(value).font(SilicaTypography.telemetryValue).foregroundColor(color)
        }
    }

    private func analysisHeadline(metrics: SiliconRoofMetrics) -> String {
        if metrics.isSLCCacheAssisted { return "Cache changes the comparison." }
        if let gap = metrics.marginToGoal { return gap <= 0.0 ? "Roof goal reached." : String(format: "%.1f points to goal.", gap) }
        return "Reference roof required."
    }

    private func analysisBody(metrics: SiliconRoofMetrics) -> String {
        if metrics.isSLCCacheAssisted {
            let ref = formatOptional(metrics.dramReferenceGBs, "%.1f GB/s", fallback: "the measured DRAM roof")
            return "The system-level cache lifts effective throughput above \(ref). Report this figure with the *SLC marker rather than claiming higher DRAM bandwidth."
        }
        if let above = metrics.marginAboveFloor {
            return above >= 0.0
                ? String(format: "The %@ kernel clears the 99.0%% floor by %.1f percentage points on %@.", metrics.kernelName, above, metrics.backendLabel)
                : String(format: "The %@ kernel sits %.1f percentage points below the 99.0%% floor.", metrics.kernelName, abs(above))
        }
        return "Run a matching cold-DRAM roof calibration on this device to calculate the exact roof percentage."
    }
}

/// Animated Sand-to-Silicon Monolith & Micro-Sprite lithography strip.
private struct SilicaMonolithStrip: View {
    let waveMode: ChladniMode
    let theme: SilicaTheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var frame = 0

    var body: some View {
        let activeFrame = reduceMotion ? 0 : frame
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("LITHOGRAPHY SILICON MONOLITH").sectionKicker(theme)
                Spacer()
                Text("MODE \(waveMode.label)").font(SilicaTypography.microMono).foregroundColor(theme.sandGold)
            }
            HStack(spacing: 12) {
                Canvas { ctx, size in drawMonolith(ctx: ctx, size: size, activeFrame: activeFrame) }
                    .frame(height: 84).silicaBox(fill: theme.dieBackground, stroke: theme.borderHairline)
                HStack(spacing: 8) {
                    spriteBadge(2, "AGX", active: activeFrame % 3 == 0)
                    spriteBadge(0, "ROOF", active: activeFrame % 3 == 1)
                    spriteBadge(4, "EVOLVE", active: activeFrame % 3 == 2)
                }
            }
        }
        .padding(14).silicaCard(cornerRadius: 12)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("SandRunes lithography monolith illustration, mode \(waveMode.label)")
        .task(id: reduceMotion) {
            guard !reduceMotion else {
                frame = 0
                return
            }
            while !Task.isCancelled {
                do { try await Task.sleep(nanoseconds: 140_000_000) } catch { return }
                frame &+= 1
            }
        }
    }

    private func drawMonolith(ctx: GraphicsContext, size: CGSize, activeFrame: Int) {
        let w = max(1.0, Double(size.width))
        let h = max(1.0, Double(size.height))
        ctx.fill(Path(CGRect(origin: .zero, size: size)), with: .color(theme.dieBackground))
        var d1 = Path()
        d1.move(to: CGPoint(x: 0.0, y: h))
        for x in stride(from: 0.0, through: w, by: 4.0) {
            d1.addLine(to: CGPoint(x: x, y: h * 0.62 - abs(sin(x * 0.025 + 0.4)) * h * 0.16))
        }
        d1.addLine(to: CGPoint(x: w, y: h))
        d1.closeSubpath()
        ctx.fill(d1, with: .color(theme.duneOchre.opacity(theme.isDark ? 0.55 : 0.28)))
        let traceY = h * 0.84
        ctx.fill(Path(CGRect(x: 0.0, y: h * 0.78, width: w, height: h * 0.22)), with: .color(theme.surfaceWell))
        var trace = Path()
        trace.move(to: CGPoint(x: 10.0, y: traceY))
        trace.addLine(to: CGPoint(x: w - 10.0, y: traceY))
        ctx.stroke(trace, with: .color(theme.euvCyan.opacity(0.45)), lineWidth: 1.5)
        let pulseX = 12.0 + Double((activeFrame * 6) % max(24, Int(w - 24.0)))
        ctx.fill(Path(CGRect(x: pulseX, y: traceY - 2.0, width: 14.0, height: 4.0)), with: .color(theme.euvCyan))
        let mw = min(44.0, w * 0.18), mh = h * 0.66, mx = (w - mw) * 0.5, my = h * 0.14
        let monoRect = CGRect(x: mx, y: my, width: mw, height: mh)
        ctx.fill(Path(monoRect), with: .color(theme.surface))
        ctx.stroke(Path(monoRect), with: .color(theme.accentCopper), lineWidth: 1.5)
        ctx.fill(Path(CGRect(x: mx, y: my, width: mw, height: 2.5)), with: .color(theme.euvCyan))
        let activePin = activeFrame % 7
        for pin in 0..<7 {
            let py = my + 8.0 + Double(pin) * ((mh - 16.0) / 6.0)
            let pinCol = (pin == activePin) ? theme.euvCyan : theme.sandGold.opacity(0.75)
            ctx.fill(Path(CGRect(x: mx - 5.0, y: py, width: 4.0, height: 2.5)), with: .color(pinCol))
            ctx.fill(Path(CGRect(x: mx + mw + 1.0, y: py, width: 4.0, height: 2.5)), with: .color(pinCol))
        }
    }

    private func spriteBadge(_ index: Int, _ label: String, active: Bool) -> some View {
        VStack(spacing: 5) {
            ZStack {
                RoundedRectangle(cornerRadius: 7, style: .continuous).fill(theme.surfaceWell)
                    .overlay(RoundedRectangle(cornerRadius: 7, style: .continuous).strokeBorder(active ? theme.euvCyan.opacity(0.65) : theme.borderHairline, lineWidth: 1))
                WaferRune(index: index).stroke(active ? theme.euvCyan : theme.accentCopper, lineWidth: 1.5).frame(width: 22, height: 22)
            }
            .frame(width: 44, height: 44)
            Text(label).font(SilicaTypography.microMono).foregroundColor(theme.sandGold)
        }
    }
}

/// Models & Settings tab with Jetsam memory budget meter, GGUF selector, and appearance toggle.
public struct ModelsSettingsTabView: View {
    @ObservedObject var viewModel: SandruneMobileViewModel
    @Environment(\.colorScheme) private var colorScheme
    @State private var localFileImporter = false
    @State private var engramFileImporter = false
    @State private var engramTarget: SandruneModelItem?
    @State private var engramIdentity: SandruneFileIdentity?
    private let viewport: SilicaViewportClass
    private let onRequestImport: (() -> Void)?
    private let onConnectMesh: (() -> Void)?

    public init(viewModel: SandruneMobileViewModel, viewport: SilicaViewportClass = SilicaViewportClass(width: 390, height: 844), onRequestImport: (() -> Void)? = nil, onConnectMesh: (() -> Void)? = nil) {
        self.viewModel = viewModel
        self.viewport = viewport
        self.onRequestImport = onRequestImport
        self.onConnectMesh = onConnectMesh
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        #if canImport(UniformTypeIdentifiers)
        if onRequestImport != nil {
            modelsContent(theme: theme)
        } else {
            modelsContent(theme: theme)
                .fileImporter(isPresented: $localFileImporter, allowedContentTypes: [.data, .item], allowsMultipleSelection: false) { handleModelImport($0, viewModel: viewModel) }
        }
        #else
        modelsContent(theme: theme)
        #endif
    }

    private func modelsContent(theme: SilicaTheme) -> some View {
        SilicaTwoPaneContainer(useTwoPane: viewport.useTwoPane, title: "Models", hideNavBar: viewport.useNavRail, secondaryFraction: 0.42, secondaryMin: 320, secondaryMax: 430, refreshAction: { await viewModel.refreshModels() }) {
            if !viewport.useTwoPane {
                memoryBudgetCard(theme: theme)
                zeroSwapEnvelopeCard(theme: theme)
            }
            if let err = viewModel.statusError { silicaErrorBanner(err, theme: theme) }
            modelCatalogCard(theme: theme)
        } secondary: {
            if viewport.useTwoPane {
                memoryBudgetCard(theme: theme)
                zeroSwapEnvelopeCard(theme: theme)
                VStack(alignment: .leading, spacing: 8) {
                    Text("SEGMENTED MEMORY RAIL").sectionKicker(theme)
                    MemoryRail(viewModel: viewModel, theme: theme)
                }.silicaCardSection()
                selectedModelPreflightCard(theme: theme)
            }
            settingsCard(theme: theme)
        }
    }

    private func zeroSwapEnvelopeCard(theme: SilicaTheme) -> some View {
        let env = viewModel.zeroSwapEnvelope
        let badgeColor: Color = {
            switch env.verdict {
            case .fitsInVramZeroSwap: return theme.roofVerified
            case .fitsHybridZeroSwap: return theme.euvCyan
            case .rejectedSwapThrashRisk: return theme.slcAmber
            case .rejectedOomUnsafe: return theme.criticalRed
            }
        }()
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("02C // ZERO-SWAP ENVELOPE").labelBold(theme)
                Spacer()
                silicaBadge(env.verdict.shortLabel, fg: badgeColor, bg: badgeColor.opacity(0.14))
            }
            Text(String(format: "%@ (%@) \u{00B7} %.2f GiB total vs %.2f GiB safe budget", env.modelName, env.quantFormat, env.totalGiB, env.safeBudgetGiB)).font(SilicaTypography.captionMono).foregroundColor(theme.textPrimary)
            Text(String(format: "Weights %.2fG + KV %.2fG + Scratch %.2fG \u{00B7} Zero-swap gate", env.weightsGiB, env.kvGiB, env.scratchGiB)).font(SilicaTypography.microMono).foregroundColor(theme.textMuted)
        }
        .silicaCardSection().accessibilityElement(children: .combine)
    }

    private func selectedModelPreflightCard(theme: SilicaTheme) -> some View {
        let fits = viewModel.lastMemoryBudget?.fitsInBudget ?? true
        return VStack(alignment: .leading, spacing: 8) {
            Text("SELECTED MODEL PREFLIGHT").sectionKicker(theme)
            if let model = viewModel.selectedModel {
                HStack {
                    Text("\(model.name) \u{00B7} \(model.parameterScale)").font(SilicaTypography.cardTitle).foregroundColor(theme.textPrimary)
                    Spacer()
                    Text(fits ? "FITS" : "OVER LIMIT").font(SilicaTypography.microMono.weight(.semibold)).foregroundColor(fits ? theme.roofVerified : theme.criticalRed)
                }
                Text(String(format: "Quant: %@ \u{00B7} Weights: %.2f GiB \u{00B7} Source: %@", model.quantFormat, model.sizeGiB, model.fileURL != nil ? "Staged local GGUF" : "Catalog entry (import file to load)"))
                    .font(SilicaTypography.captionMono).foregroundColor(theme.textSecondary)
            } else {
                Text("Select a model to inspect its Jetsam memory estimate.").font(SilicaTypography.caption).foregroundColor(theme.textSecondary)
            }
        }
        .silicaCardSection()
    }

    private func memoryBudgetCard(theme: SilicaTheme) -> some View {
        let budget = viewModel.lastMemoryBudget
        let totalGiB = Double(budget?.estimatedTotalBytes ?? 0) / gibBytes
        let rawLimitBytes = budget?.effectiveLimitBytes ?? 0
        let hasValidLimit = rawLimitBytes > 0
        let limitGiB = hasValidLimit ? Double(rawLimitBytes) / gibBytes : 0.0
        let fraction = (hasValidLimit && limitGiB > 0) ? (totalGiB / limitGiB) : 0.0
        let fits = budget?.fitsInBudget ?? true
        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("JETSAM MEMORY BUDGET").sectionKicker(theme)
                Spacer()
                Text(hasValidLimit ? (fits ? "FITS HEADROOM" : "EXCEEDS LIMIT") : "PENDING")
                    .font(SilicaTypography.microMono.weight(.semibold))
                    .foregroundColor(hasValidLimit ? (fits ? theme.roofVerified : theme.criticalRed) : theme.textMuted)
            }
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(String(format: "%.2f GiB", totalGiB)).font(SilicaTypography.telemetryValue).foregroundColor(theme.textPrimary)
                Text(hasValidLimit ? String(format: "of %.2f GiB limit (512 MiB headroom)", limitGiB) : "Jetsam budget pending").font(SilicaTypography.caption).foregroundColor(theme.textMuted)
            }
            silicaProgressBar(fraction: fraction, fill: fits ? theme.euvCyan : theme.criticalRed, track: theme.borderHairline)
        }
        .padding(16).silicaInstrumentWell(cornerRadius: 14).accessibilityElement(children: .combine)
    }

    private func modelCatalogCard(theme: SilicaTheme) -> some View {
        let rawLimitBytes = viewModel.lastMemoryBudget?.effectiveLimitBytes ?? 0
        let limitGiB = rawLimitBytes > 0 ? Double(rawLimitBytes) / gibBytes : 4.0
        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text("03 // LOCAL GGUF LIBRARY").labelBold(theme)
                Spacer()
                Button {
                    Task { await viewModel.refreshModels() }
                    SilicaHaptics.lightImpact()
                } label: {
                    Label("Refresh", systemImage: "arrow.clockwise").font(SilicaTypography.captionMono.weight(.semibold)).foregroundColor(theme.textSecondary).frame(minHeight: 44)
                }
                .disabled(viewModel.isLoadingModel || viewModel.isGenerating)
                .accessibilityLabel("Refresh local GGUF models from Files and Documents")
                #if canImport(UniformTypeIdentifiers)
                Button {
                    guard let selected = viewModel.selectedModel, let url = selected.fileURL,
                          viewModel.loadedModelID == nil else { return }
                    guard let identity = try? SandruneFileIdentity.capture(url) else { viewModel.statusError = SandruneFileIdentity.changed.localizedDescription; return }
                    engramTarget = selected; engramIdentity = identity
                    engramFileImporter = true
                    SilicaHaptics.selectionChanged()
                } label: {
                    Text("Load selected + .keng").font(SilicaTypography.microMono.weight(.semibold)).foregroundColor(theme.textSecondary).frame(minHeight: 44)
                }
                .disabled(viewModel.isLoadingModel || viewModel.isGenerating || viewModel.loadedModelID != nil || viewModel.selectedModel?.fileURL == nil)
                .accessibilityLabel("Load selected model with an explicitly chosen trusted KENG file")
                .fileImporter(isPresented: $engramFileImporter, allowedContentTypes: [.data, .item], allowsMultipleSelection: false) { result in
                    let target = engramTarget, identity = engramIdentity
                    engramTarget = nil; engramIdentity = nil
                    if case .success(let urls) = result, let picked = urls.first, let target, let identity {
                        Task { await viewModel.loadExplicitModel(target, expected: identity, sidecar: picked) }
                    }
                }
                Button {
                    if let trigger = onRequestImport { trigger() } else { localFileImporter = true }
                    SilicaHaptics.selectionChanged()
                } label: {
                    Label("Import GGUF", systemImage: "folder.badge.plus").font(SilicaTypography.captionMono.weight(.semibold)).foregroundColor(theme.euvCyan).frame(minHeight: 44)
                }
                .disabled(viewModel.isLoadingModel || viewModel.isGenerating)
                .accessibilityLabel("Import local GGUF model")
                .accessibilityHint("Opens Files to import a local GGUF model")
                #endif
            }
            if viewModel.models.isEmpty {
                VStack(alignment: .leading, spacing: 10) {
                    Text("No models in library. Drop .gguf files into Files -> SandRunes (Documents) and tap Refresh, tap Import GGUF, or connect to a remote Fleet Mesh host.").font(SilicaTypography.caption).foregroundColor(theme.textSecondary)
                    if let connect = onConnectMesh {
                        silicaActionButton("Connect to Fleet Mesh", theme: theme, primary: false) {
                            connect()
                            SilicaHaptics.selectionChanged()
                        }
                        .accessibilityLabel("Connect to Fleet Mesh")
                    }
                }
            } else {
                ForEach(viewModel.models) { item in
                    let isSelected = (viewModel.selectedModelID == item.id)
                    let isLoaded = (viewModel.loadedModelID == item.id)
                    let fitsLimit = item.sizeGiB <= limitGiB
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 8) {
                                Text("\(item.name) \u{00B7} \(item.parameterScale)").font(SilicaTypography.cardTitle).foregroundColor(isSelected ? theme.euvCyan : theme.textPrimary)
                                silicaBadge(item.quantFormat, fg: theme.euvCyan, bg: theme.euvCyanSoft, hPad: 6, vPad: 2)
                                if item.engramURL != nil { silicaBadge("UNVERIFIED .keng", fg: theme.textMuted, bg: theme.surfaceWell, hPad: 6, vPad: 2) }
                            }
                            Text(item.fileURL != nil ? (item.engramURL != nil ? "Staged local file + unverified .keng hint" : "Staged local file") : (fitsLimit ? "Fits device headroom" : "Exceeds current Jetsam limit"))
                                .font(SilicaTypography.microMono).foregroundColor(fitsLimit ? theme.textMuted : theme.criticalRed)
                        }
                        Spacer()
                        Text(String(format: "%.1f GiB", item.sizeGiB)).font(SilicaTypography.telemetryMono).foregroundColor(theme.textSecondary)
                        if item.fileURL != nil && !isLoaded {
                            silicaTrashButton("Delete \(item.name)", theme: theme) { viewModel.deleteImportedModel(item) }
                        }
                        silicaLoadButton(viewModel: viewModel, item: item, isLoaded: isLoaded, theme: theme)
                    }
                    .padding(.vertical, 8).contentShape(Rectangle())
                    .onTapGesture {
                        viewModel.selectedModelID = item.id
                        Task { await viewModel.refreshTelemetry() }
                        SilicaHaptics.selectionChanged()
                    }
                    if item.id != viewModel.models.last?.id { Divider().overlay(theme.borderHairline) }
                }
            }
        }
        .silicaCardSection()
    }

    private func settingsCard(theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("04 // APPEARANCE & RUNTIME").labelBold(theme)
            Picker("Appearance", selection: $viewModel.appearance) {
                ForEach(SilicaAppearance.allCases) { mode in Text(mode.displayName).tag(mode) }
            }
            .pickerStyle(.segmented).accessibilityLabel("Theme appearance")
            optionPickerRow("Context window", readout: "\(viewModel.contextSize) tokens", hint: viewModel.loadedModel != nil ? "Reload model to apply context window changes." : nil, options: [UInt32(2048), 4096, 8192, 16384], selected: viewModel.contextSize, disabled: viewModel.isGenerating || viewModel.isLoadingModel, label: { "\($0 / 1024)k" }, theme: theme) { ctx in
                viewModel.contextSize = ctx
                Task { await viewModel.refreshTelemetry() }
                SilicaHaptics.selectionChanged()
            }
            optionPickerRow("Max generation", readout: "\(viewModel.maxTokens) tokens", hint: nil, options: [Int32(256), 512, 1024, 2048], selected: viewModel.maxTokens, disabled: viewModel.isGenerating, label: { "\($0)" }, theme: theme) { tok in
                viewModel.maxTokens = tok
                SilicaHaptics.selectionChanged()
            }
            Toggle(isOn: $viewModel.useCustomRemoteSampling) {
                Text("Override Remote Server Sampling").font(SilicaTypography.body).foregroundColor(theme.textSecondary)
            }
            .tint(theme.euvCyan)
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("Temperature").font(SilicaTypography.body).foregroundColor(theme.textSecondary)
                    Spacer()
                    Text(String(format: "%.2f", viewModel.temperature)).font(SilicaTypography.telemetryMono).foregroundColor(theme.euvCyan)
                }
                Slider(value: $viewModel.temperature, in: 0.0...1.5, step: 0.05).tint(theme.euvCyan).accessibilityLabel("Sampling temperature")
            }
        }
        .silicaCardSection()
    }

    private func optionPickerRow<T: Hashable>(_ title: String, readout: String, hint: String?, options: [T], selected: T, disabled: Bool, label: @escaping (T) -> String, theme: SilicaTheme, onSelect: @escaping (T) -> Void) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title).font(SilicaTypography.body).foregroundColor(theme.textSecondary)
                Spacer()
                Text(readout).font(SilicaTypography.telemetryMono).foregroundColor(theme.euvCyan)
            }
            if let hint = hint { Text(hint).font(SilicaTypography.microMono).foregroundColor(theme.textMuted) }
            HStack(spacing: 6) {
                ForEach(options, id: \.self) { opt in
                    let isSelected = opt == selected
                    Button(label(opt)) { onSelect(opt) }
                        .font(SilicaTypography.captionMono.weight(.semibold))
                        .foregroundColor(isSelected ? theme.onAccent : theme.textSecondary)
                        .frame(maxWidth: .infinity, minHeight: 44)
                        .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(isSelected ? theme.euvCyan : theme.surfaceWell))
                        .disabled(disabled)
                }
            }
        }
    }
}

private struct CodeReceiptsWorkspaceView: View {
    @ObservedObject var viewModel: SandruneMobileViewModel
    let viewport: SilicaViewportClass
    let waveMode: ChladniMode
    let theme: SilicaTheme
    var onAddMeshPeer: (() -> Void)? = nil
    var onOpenChat: (() -> Void)? = nil

    var body: some View {
        SilicaTwoPaneContainer(useTwoPane: viewport.useTwoPane, title: "Code", hideNavBar: viewport.useNavRail, secondaryFraction: 0.48, secondaryMin: 340, secondaryMax: 480) {
            fleetMeshCard
            receiptsCard
        } secondary: {
            SiliconRoofGaugeView(metrics: viewModel.roofMetrics, waveMode: waveMode, stageHeight: viewport.isCompactHeight ? 184 : 216)
            VStack(alignment: .leading, spacing: 8) {
                Text("ACTIVE KERNEL MEMORY RAIL").sectionKicker(theme)
                MemoryRail(viewModel: viewModel, theme: theme)
            }.silicaCardSection()
        }
    }

    private var fleetMeshCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("03A // LIVE FLEET MESH & PAIRING").sectionKicker(theme, color: theme.euvCyan)
                Spacer()
                Button { Task { await viewModel.refreshMeshPeers() } } label: {
                    Text("Refresh").font(SilicaTypography.microMono.weight(.semibold)).foregroundColor(theme.textSecondary).frame(minHeight: 44)
                }
                if let addPeer = onAddMeshPeer {
                    Button(action: addPeer) { Text("+ Pair / Host").font(SilicaTypography.microMono.weight(.semibold)).foregroundColor(theme.euvCyan).frame(minHeight: 44) }
                }
            }
            if viewModel.chatEligibleMeshPeers.isEmpty {
                Text("No fleet peers discovered. Tap + Pair / Host to add a Tailnet host or paste a sandrunes://pair URI.").font(SilicaTypography.caption).foregroundColor(theme.textSecondary)
            } else {
                ForEach(viewModel.chatEligibleMeshPeers) { peer in
                    let isSelected = (viewModel.selectedMeshPeerID == peer.id)
                    HStack(spacing: 10) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(peer.name).font(SilicaTypography.captionMono.weight(.semibold)).foregroundColor(isSelected ? theme.euvCyan : theme.textPrimary)
                            Text(peer.displaySubtitle).font(SilicaTypography.microMono).foregroundColor(theme.textMuted)
                            if let probeErr = peer.modelProbeError, !probeErr.isEmpty {
                                Text(probeErr).font(SilicaTypography.microMono).foregroundColor(theme.slcAmber)
                            }
                        }
                        Spacer()
                        Button {
                            viewModel.selectMeshPeer(isSelected ? nil : peer.id)
                            if !isSelected { onOpenChat?() }
                        } label: {
                            Text(isSelected ? "Active" : "Connect").font(SilicaTypography.microMono.weight(.semibold))
                                .foregroundColor(isSelected ? theme.textPrimary : theme.onAccent)
                                .padding(.horizontal, 10).frame(minHeight: 44)
                                .background(isSelected ? theme.surfaceWell : theme.euvCyan)
                                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        }
                        if peer.isSaved {
                            silicaTrashButton("Remove \(peer.name)", theme: theme) { viewModel.removeMeshPeer(id: peer.id) }
                        }
                    }
                }
            }
        }
        .silicaCardSection()
    }

    private var receiptsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("CODE MODE / LOCAL ROOF RECEIPTS").sectionKicker(theme)
                Spacer()
                Text("\(viewModel.kernelRecords.count) verified").font(SilicaTypography.microMono).foregroundColor(theme.roofVerified)
            }
            if viewModel.kernelRecords.isEmpty {
                Text("No local roof receipts recorded yet. Tap Sync to collect device kernel telemetry.").font(SilicaTypography.caption).foregroundColor(theme.textSecondary)
            } else {
                ForEach(viewModel.kernelRecords.indices, id: \.self) { i in
                    let rec = viewModel.kernelRecords[i]
                    let isSelected = (i == viewModel.selectedKernelIndex)
                    let bwSpoken = formatOptional(rec.bandwidthGBs, "%.1f gigabytes per second", fallback: "bandwidth pending")
                    let pctSpoken = rec.isSLCCacheAssisted ? "SLC cache assisted" : formatOptional(rec.roofPercent, "%.1f percent", fallback: "roof unavailable")
                    Button { viewModel.selectKernel(index: i) } label: {
                        VStack(alignment: .leading, spacing: 6) {
                            RoofReceipt(kernel: rec.kernelName, percent: rec.roofPercent, assisted: rec.isSLCCacheAssisted, theme: theme)
                            HStack {
                                Text(formatOptional(rec.bandwidthGBs, "Measured %.1f GB/s", fallback: "Bandwidth pending"))
                                Spacer()
                                if let ref = rec.dramReferenceGBs { Text(String(format: "Ref %.1f GB/s", ref)) }
                            }
                            .font(SilicaTypography.microMono).foregroundColor(theme.textMuted).padding(.horizontal, 12).padding(.bottom, 8)
                        }
                        .frame(minHeight: 48)
                        .silicaBox(fill: theme.surfaceWell, stroke: isSelected ? theme.euvCyan : theme.borderHairline, cornerRadius: 10, lineWidth: isSelected ? 1.5 : 1)
                    }
                    .accessibilityLabel("Roof receipt \(rec.kernelName), \(bwSpoken), \(pctSpoken)")
                    .accessibilityAddTraits(isSelected ? .isSelected : [])
                }
            }
        }
        .silicaCardSection()
    }
}

private struct EvolveLedgerWorkspaceView: View {
    @ObservedObject var viewModel: SandruneMobileViewModel
    let viewport: SilicaViewportClass
    let waveMode: ChladniMode
    let theme: SilicaTheme
    let onOpenChat: () -> Void

    var body: some View {
        let rates = viewModel.messages.compactMap { $0.tokensPerSecond }
        SilicaTwoPaneContainer(useTwoPane: viewport.useTwoPane, title: "Evolve", hideNavBar: viewport.useNavRail, secondaryFraction: 0.48, secondaryMin: 340, secondaryMax: 480) {
            kpiStrip(rates: rates)
            throughputLedgerCard(rates: rates)
        } secondary: {
            VStack(alignment: .leading, spacing: 8) {
                Text("MEMORY & SPARKLINE").sectionKicker(theme)
                MemoryRail(viewModel: viewModel, theme: theme)
            }.silicaCardSection()
            SiliconRoofGaugeView(metrics: viewModel.roofMetrics, waveMode: waveMode, stageHeight: viewport.isCompactHeight ? 184 : 216)
        }
    }

    private func kpiStrip(rates: [Double]) -> some View {
        let mean = rates.isEmpty ? nil : (rates.reduce(0, +) / Double(rates.count))
        return LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)], spacing: 10) {
            silicaKpiTile("Measured runs", "\(rates.count)", accent: theme.textPrimary, theme: theme, micro: true)
            silicaKpiTile("Latest rate", formatOptional(rates.last, "%.1f t/s"), accent: theme.roofVerified, theme: theme, micro: true)
            silicaKpiTile("Session mean", formatOptional(mean, "%.1f t/s"), accent: theme.euvCyan, theme: theme, micro: true)
            silicaKpiTile("Session peak", formatOptional(rates.max(), "%.1f t/s"), accent: theme.accentCopper, theme: theme, micro: true)
        }
    }

    private func throughputLedgerCard(rates: [Double]) -> some View {
        let peak = max(0.001, rates.max() ?? 1.0)
        return VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("EVOLVE / LOCAL THROUGHPUT HISTORY").sectionKicker(theme)
                Spacer()
                Text("0-based scale").font(SilicaTypography.microMono).foregroundColor(theme.textMuted)
            }
            if rates.isEmpty {
                VStack(alignment: .leading, spacing: 10) {
                    Text("No measured inference runs in this session yet.").font(SilicaTypography.body).foregroundColor(theme.textSecondary)
                    silicaActionButton("Run a prompt in Chat", theme: theme, radius: 9, hPad: 14, action: onOpenChat)
                }
            } else {
                ForEach(rates.indices, id: \.self) { i in
                    VStack(alignment: .leading, spacing: 5) {
                        HStack {
                            Text(String(format: "Run %d", i + 1)).font(SilicaTypography.captionMono).foregroundColor(theme.textSecondary)
                            Spacer()
                            Text(String(format: "%.1f t/s", rates[i])).font(SilicaTypography.telemetryMono.weight(.semibold)).foregroundColor(theme.textPrimary)
                        }
                        silicaProgressBar(fraction: rates[i] / peak, fill: i == rates.count - 1 ? theme.accentCopper : theme.euvCyan, track: theme.surfaceWell, radius: 3, minWidth: 4)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
        }
        .silicaCardSection()
    }
}

private struct SilicaNavBarVisibilityModifier: ViewModifier {
    let hidden: Bool
    func body(content: Content) -> some View {
        #if os(iOS)
        content.toolbar(hidden ? .hidden : .visible, for: .navigationBar)
        #else
        content
        #endif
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
            Text(assisted ? "*SLC" : formatOptional(percent, "%.1f%%", fallback: "Unavailable")).foregroundColor(theme.textPrimary)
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

private enum VoiceListeningKey: EnvironmentKey { static let defaultValue = false }
private enum DictationKey: EnvironmentKey { static let defaultValue: (@MainActor (Binding<String>) -> Void)? = nil }
private enum StreamKey: EnvironmentKey { static let defaultValue: SandruneStreamSnapshot? = nil }

public extension EnvironmentValues {
    var sandruneDictation: (@MainActor (Binding<String>) -> Void)? {
        get { self[DictationKey.self] }
        set { self[DictationKey.self] = newValue }
    }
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
            }.frame(maxHeight: 220)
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
                let count = stream?.reasoningTokenCount.map(String.init)
                    ?? "~" + String(reasoningText.split(whereSeparator: { $0.isWhitespace }).count)
                VStack(alignment: .leading, spacing: 0) {
                    Button { expanded.toggle() } label: {
                        Text(verbatim: (expanded ? "- " : "+ ") + "<THINKING TRACE>  \(count) tok")
                            .frame(maxWidth: .infinity, minHeight: 48, alignment: .leading).contentShape(Rectangle())
                    }
                    .foregroundColor(theme.euvCyan)
                    .accessibilityValue(expanded ? "Expanded" : "Collapsed")
                    if expanded {
                        Text(verbatim: reasoningText).foregroundColor(theme.textSecondary).padding(.bottom, 10)
                    }
                }
                .font(SilicaTypography.captionMono).padding(.horizontal, 10)
                .background(theme.euvCyanSoft)
                .overlay(alignment: .leading) { Rectangle().fill(theme.euvCyan).frame(width: 2) }
            }
            if !text.isEmpty {
                Text(verbatim: text).font(SilicaTypography.body).foregroundColor(theme.textPrimary)
            } else if reasoningText.isEmpty {
                Text(verbatim: "...").font(SilicaTypography.captionMono).foregroundColor(theme.textMuted)
            }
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
        String(UnicodeScalar(0x2800 + left[level(i)] + right[level(i + 1)])!)
    }.joined()
}

private struct MemoryRail: View {
    @Environment(\.accessibilityReduceMotion) private var reduced
    @State private var visible = 0
    @ObservedObject var viewModel: SandruneMobileViewModel
    let theme: SilicaTheme

    var body: some View {
        let budget = viewModel.lastMemoryBudget
        let total = Double(budget?.estimatedTotalBytes ?? 0) / gibBytes
        let limit = Double(budget?.effectiveLimitBytes ?? 0) / gibBytes
        let rawRatio = limit > 0 ? (total / limit) : 0
        let used = Int((rawRatio.isFinite ? max(0.0, min(1.0, rawRatio)) : 0.0) * 16.0)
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
            }
            .accessibilityHidden(true)
            HStack {
                Text(limit > 0 ? String(format: "Jetsam %.1f / %.1f GiB", total, limit) : "Jetsam unavailable").font(SilicaTypography.microMono).foregroundColor(theme.textSecondary)
                Spacer()
                Text(sparkline(reduced ? history : Array(history.prefix(visible)))).foregroundColor(theme.euvCyan).accessibilityHidden(true)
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
        if i == used - 1 { return theme.euvCyan }
        if i == used - 2 { return theme.accentCopper }
        return theme.roofVerified
    }
}
#endif
