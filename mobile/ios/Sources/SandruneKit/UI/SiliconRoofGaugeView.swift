import Foundation

#if canImport(SwiftUI)
import SwiftUI
#endif

public enum SandruneThermalLevel: String, Equatable, Sendable {
    case nominal, fair, serious, critical

    public var label: String {
        switch self {
        case .nominal: return "Nominal"
        case .fair: return "Fair"
        case .serious: return "Warm"
        case .critical: return "Thermal limit"
        }
    }

    public static var current: SandruneThermalLevel {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return .nominal
        case .fair: return .fair
        case .serious: return .serious
        case .critical: return .critical
        @unknown default: return .nominal
        }
    }
}

public enum SiliconRoofVerdict: String, Equatable, Sendable {
    case belowFloor = "Below floor"
    case floorCleared = "Floor cleared"
    case goalReached = "Goal reached"
    case cacheAssisted = "Effective *SLC"
    case roofUnavailable = "Roof unavailable"
}

public struct SiliconRoofMetrics: Equatable, Sendable {
    public static let floorPercent: Double = 99.0
    public static let goalPercent: Double = 99.9
    public static let vernierMinPercent: Double = 98.0
    public static let vernierMaxPercent: Double = 100.0
    public static let vernierTickCount: Int = 81
    public static let floorTickIndex: Int = 40
    public static let goalTickIndex: Int = 76

    public let deviceName: String
    public let kernelName: String
    public let backendLabel: String
    public let roofPercent: Double?
    public let bandwidthGBs: Double?
    public let dramReferenceGBs: Double?
    public let tokensPerSecond: Double?
    public let isSLCCacheAssisted: Bool
    public let thermalLevel: SandruneThermalLevel

    public init(deviceName: String, kernelName: String, backendLabel: String = "Metal", roofPercent: Double?, bandwidthGBs: Double?, dramReferenceGBs: Double? = nil, tokensPerSecond: Double? = nil, isSLCCacheAssisted: Bool = false, thermalLevel: SandruneThermalLevel = .nominal) {
        self.deviceName = deviceName
        self.kernelName = kernelName
        self.backendLabel = backendLabel
        self.roofPercent = roofPercent
        self.bandwidthGBs = bandwidthGBs
        self.dramReferenceGBs = dramReferenceGBs
        self.tokensPerSecond = tokensPerSecond
        self.isSLCCacheAssisted = isSLCCacheAssisted
        self.thermalLevel = thermalLevel
    }

    public var clampedFullFraction: Double { roofPercent.map { max(0.0, min(1.0, $0 / 100.0)) } ?? 0.0 }
    public var vernierFraction: Double { roofPercent.map { max(0.0, min(1.0, ($0 - Self.vernierMinPercent) / (Self.vernierMaxPercent - Self.vernierMinPercent))) } ?? 0.0 }
    public var marginAboveFloor: Double? { roofPercent.map { $0 - Self.floorPercent } }
    public var marginToGoal: Double? { roofPercent.map { Self.goalPercent - $0 } }
    public var memoryPathBadge: String { isSLCCacheAssisted ? "*SLC" : "DRAM" }

    public var verdict: SiliconRoofVerdict {
        if isSLCCacheAssisted { return .cacheAssisted }
        guard let pct = roofPercent else { return .roofUnavailable }
        return pct >= Self.goalPercent ? .goalReached : (pct >= Self.floorPercent ? .floorCleared : .belowFloor)
    }

    public var accessibilitySummary: String {
        let parts: [String?] = [
            roofPercent.map { String(format: "Memory roof %.1f percent.", $0) } ?? "Memory roof unavailable.",
            deviceName, kernelName, "using", backendLabel,
            bandwidthGBs.map { String(format: "%.1f gigabytes per second.", $0) } ?? "Bandwidth unavailable.",
            tokensPerSecond.map { String(format: "%.1f tokens per second.", $0) },
            isSLCCacheAssisted ? "System-level cache assisted." : "Direct DRAM path.",
            "Floor 99.0 percent. Goal 99.9 percent.", "Thermal state", "\(thermalLevel.label)."
        ]
        return parts.compactMap { $0 }.joined(separator: " ")
            .split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    }
}

#if canImport(SwiftUI)
public struct SiliconRoofGaugeView: View {
    public let metrics: SiliconRoofMetrics
    public let waveMode: ChladniMode
    public let stageHeight: CGFloat
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var clockPhase: Double = ChladniFieldMath.staticPhase

    public init(metrics: SiliconRoofMetrics, waveMode: ChladniMode, stageHeight: CGFloat = 216) {
        self.metrics = metrics
        self.waveMode = waveMode
        self.stageHeight = min(360, max(184, stageHeight.isFinite ? stageHeight : 216))
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        let activePhase = reduceMotion ? ChladniFieldMath.staticPhase : clockPhase
        VStack(spacing: 0) {
            GeometryReader { geo in
                let wideHero = geo.size.width >= 520
                let dialHeight = max(88, stageHeight - (wideHero ? 64 : 78))
                let hPad: CGFloat = wideHero ? 16 : 10
                let hudWidth = geo.size.width * (wideHero ? 0.44 : 0.46)
                let plateWidth = min(stageHeight - 16, geo.size.width * (wideHero ? 0.42 : 0.44))
                let busStart = hPad + hudWidth
                let busEnd = max(busStart + 8, geo.size.width - hPad - plateWidth)
                ZStack {
                    photolithographyBackdrop(theme: theme, phase: activePhase, busStartX: busStart, busEndX: busEnd)
                    HStack(spacing: wideHero ? 14 : 6) {
                        reticleHUD(theme: theme, wideHero: wideHero, dialHeight: dialHeight, availableWidth: geo.size.width)
                            .frame(width: hudWidth)
                        Spacer(minLength: 4)
                        ChladniWaveView(mode: waveMode).frame(width: plateWidth)
                    }
                    .padding(.horizontal, hPad)
                    .padding(.vertical, 10)
                }
            }
            .frame(height: stageHeight)
            .clipped()
            Divider().overlay(theme.dieDivider)
            if let pct = metrics.roofPercent { dualScaleFooter(percent: pct, theme: theme) }
            else { referenceFooter(theme: theme) }
        }
        .background(theme.dieBackground)
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(theme.borderHairline, lineWidth: 1))
        .accessibilityElement(children: .contain)
        .task(id: reduceMotion) {
            guard !reduceMotion else {
                clockPhase = ChladniFieldMath.staticPhase
                return
            }
            while !Task.isCancelled {
                do { try await Task.sleep(nanoseconds: 50_000_000) } catch { return }
                clockPhase += 0.05
            }
        }
    }

    private func photolithographyBackdrop(theme: SilicaTheme, phase: Double, busStartX: CGFloat, busEndX: CGFloat) -> some View {
        Canvas { ctx, size in
            let w = max(1.0, size.width)
            let h = max(1.0, size.height)
            ctx.fill(Path(CGRect(origin: .zero, size: size)), with: .linearGradient(Gradient(colors: [theme.diePanelTop, theme.dieBackground, theme.diePanelBottom]), startPoint: .zero, endPoint: CGPoint(x: 0, y: h)))
            let drift = phase * 0.14
            func drawDune(_ baseFrac: Double, _ amp: Double, _ freq: Double, _ ph: Double, _ fill: Color, _ crest: Color) {
                let baseY = h * baseFrac
                var path = Path()
                path.move(to: CGPoint(x: 0, y: h))
                for x in stride(from: 0.0, through: w, by: 4.0) {
                    let r = sin(x / w * .pi * freq + ph + drift * 0.08)
                    let mag = pow(abs(r), 0.78) * amp
                    path.addLine(to: CGPoint(x: x, y: baseY - (r >= 0 ? mag : -mag)))
                }
                path.addLine(to: CGPoint(x: w, y: h))
                path.closeSubpath()
                ctx.fill(path, with: .color(fill))
                ctx.stroke(path, with: .color(crest), lineWidth: 1.15)
            }
            typealias DuneSpec = (Double, Double, Double, Double, Color, Color)
            let darkDunes: [DuneSpec] = [(0.62, h * 0.11, 2.1, 0.35, theme.duneUmber.opacity(0.65), theme.euvCyan.opacity(0.24)),
                (0.76, h * 0.09, 2.6, 1.95, theme.surface.opacity(0.78), theme.euvCyan.opacity(0.28)),
                (0.89, h * 0.06, 3.0, 3.70, theme.surfaceHi.opacity(0.86), theme.accentCopper.opacity(0.36))]
            let lightDunes: [DuneSpec] = [(0.62, h * 0.11, 2.1, 0.35, theme.surfaceWell.opacity(0.65), theme.surface.opacity(0.85)),
                (0.76, h * 0.09, 2.6, 1.95, theme.surfaceWell.opacity(0.78), theme.euvCyan.opacity(0.24)),
                (0.89, h * 0.06, 3.0, 3.70, theme.surfaceHi.opacity(0.86), theme.roofVerified.opacity(0.28))]
            for (bf, a, f, p, fl, cr) in (theme.isDark ? darkDunes : lightDunes) { drawDune(bf, a, f, p, fl, cr) }

            let sx = max(4.0, min(w - 12.0, Double(busStartX)))
            let ex = max(sx + 8.0, min(w - 4.0, Double(busEndX)))
            let elbow = sx + max(8.0, ex - sx) * 0.45
            for i in 0..<12 {
                let py = h * (0.12 + Double(i) * 0.068)
                let isCyan = (i % 3 == 0)
                let tint = isCyan ? theme.euvCyan : theme.accentCopper
                let pulseColor = isCyan ? theme.euvCyan : (theme.isDark ? theme.duneCream : theme.accentCopper)
                let dyOff = (i % 2 == 0) ? -5.0 : 5.0
                var trace = Path()
                trace.move(to: CGPoint(x: sx, y: py))
                trace.addLine(to: CGPoint(x: elbow, y: py))
                trace.addLine(to: CGPoint(x: elbow + abs(dyOff), y: py + dyOff))
                trace.addLine(to: CGPoint(x: ex, y: py + dyOff))
                ctx.stroke(trace, with: .color(tint.opacity(theme.isDark ? 0.34 : 0.36)), lineWidth: 1.05)
                ctx.fill(Path(ellipseIn: CGRect(x: sx - 1.8, y: py - 1.8, width: 3.6, height: 3.6)), with: .color(tint.opacity(0.65)))
                ctx.fill(Path(ellipseIn: CGRect(x: ex - 1.8, y: py + dyOff - 1.8, width: 3.6, height: 3.6)), with: .color(tint.opacity(0.65)))
                let u = ((phase * 0.22 + Double(i) * 0.17).truncatingRemainder(dividingBy: 1.0) + 1.0).truncatingRemainder(dividingBy: 1.0)
                ctx.fill(Path(CGRect(x: sx + (elbow - sx) * u - 4.0, y: py - 1.2, width: 8.0, height: 2.4)), with: .color(pulseColor.opacity(sin(u * .pi) * 0.85)))
            }
        }
        .accessibilityHidden(true)
    }

    private func reticleHUD(theme: SilicaTheme, wideHero: Bool, dialHeight: CGFloat, availableWidth: CGFloat) -> some View {
        VStack(spacing: 4) {
            HStack(spacing: 6) {
                Text(metrics.backendLabel.uppercased() + (wideHero ? " / MEMORY ROOF" : " / ROOF"))
                    .font(SilicaTypography.microMono.weight(.bold)).tracking(0.8).foregroundColor(theme.euvCyan).lineLimit(1).minimumScaleFactor(0.75)
                Spacer(minLength: 4)
                Text(metrics.memoryPathBadge)
                    .font(SilicaTypography.microMono.weight(.semibold))
                    .foregroundColor(metrics.isSLCCacheAssisted ? theme.slcBadgeText : theme.roofVerified)
                    .padding(.horizontal, 6).padding(.vertical, 2)
                    .background((metrics.isSLCCacheAssisted ? theme.slcAmber : theme.roofVerified).opacity(0.16))
                    .clipShape(Capsule())
            }
            HStack(spacing: wideHero ? 12 : 6) {
                ZStack {
                    Canvas { ctx, size in
                        let c = CGPoint(x: size.width / 2, y: size.height / 2)
                        let r = min(size.width, size.height) * 0.39
                        var track = Path()
                        track.addArc(center: c, radius: r, startAngle: .degrees(135), endAngle: .degrees(405), clockwise: false)
                        ctx.stroke(track, with: .color(theme.dieTrackFill), lineWidth: r * 0.115)
                        for i in 0..<12 {
                            let angle = (135 + CGFloat(i) * 270 / 11) * CGFloat.pi / 180
                            var tick = Path()
                            tick.move(to: CGPoint(x: c.x + cos(angle) * r * 1.1, y: c.y + sin(angle) * r * 1.1))
                            let outer: CGFloat = i % 3 == 0 ? 1.24 : 1.17
                            tick.addLine(to: CGPoint(x: c.x + cos(angle) * r * outer, y: c.y + sin(angle) * r * outer))
                            ctx.stroke(tick, with: .color(theme.dieTextMuted), lineWidth: 1)
                        }
                    }
                    if metrics.clampedFullFraction > 0 {
                        RoofArcShape(fraction: metrics.clampedFullFraction)
                            .stroke(theme.euvCyan, style: StrokeStyle(lineWidth: max(4, dialHeight * 0.045), lineCap: .round))
                            .animation(reduceMotion ? nil : .spring(response: 0.45, dampingFraction: 0.82), value: metrics.clampedFullFraction)
                    }
                    VStack(spacing: 1) {
                        Text(metrics.roofPercent.map { String(format: "%.1f%%", $0) } ?? "--%")
                            .font(wideHero ? SilicaTypography.sectionHeader.monospacedDigit() : SilicaTypography.telemetryValue)
                            .foregroundColor(theme.dieTextPrimary)
                        Text(metrics.bandwidthGBs.map { String(format: "%.1f GB/s", $0) } ?? "-- GB/s")
                            .font(SilicaTypography.microMono.weight(.semibold))
                            .foregroundColor(theme.roofVerified)
                    }
                    .lineLimit(1).minimumScaleFactor(0.55).frame(maxWidth: availableWidth * 0.24)
                }
                .frame(minHeight: 84, maxHeight: dialHeight)

                if wideHero {
                    VStack(alignment: .leading, spacing: 5) {
                        Text(metrics.kernelName).font(SilicaTypography.cardTitle.monospaced()).foregroundColor(theme.euvCyan).lineLimit(1)
                        Text(metrics.verdict.rawValue).font(SilicaTypography.captionMono).foregroundColor(theme.dieTextSecondary).lineLimit(1)
                        if let rate = metrics.tokensPerSecond {
                            Text(String(format: "%.1f t/s", rate))
                                .font(SilicaTypography.captionMono.weight(.semibold)).foregroundColor(theme.roofVerified)
                                .padding(.horizontal, 6).padding(.vertical, 2).background(theme.roofOkSoft).clipShape(Capsule())
                        }
                        Text(metrics.thermalLevel.label).font(SilicaTypography.microMono).foregroundColor(metrics.thermalLevel == .nominal ? theme.dieTextMuted : theme.slcAmber)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            if !wideHero {
                HStack(spacing: 6) {
                    Text(metrics.verdict.rawValue).font(SilicaTypography.microMono).foregroundColor(theme.dieTextMuted).lineLimit(1)
                    if let rate = metrics.tokensPerSecond {
                        Spacer(minLength: 2)
                        Text(String(format: "%.1f t/s", rate)).font(SilicaTypography.microMono.weight(.semibold)).foregroundColor(theme.roofVerified)
                    }
                }
            }
        }
        .padding(wideHero ? 12 : 8)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(theme.surfaceWell.opacity(theme.isDark ? 0.86 : 0.92))
        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
        .overlay(alignment: .top) {
            LinearGradient(colors: [theme.euvCyan, theme.roofVerified, theme.duneOchre], startPoint: .leading, endPoint: .trailing)
                .frame(height: 2).clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
        }
        .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous).strokeBorder(theme.lineStrong.opacity(0.75), lineWidth: 1))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(metrics.accessibilitySummary)
    }

    private func dualScaleFooter(percent: Double, theme: SilicaTheme) -> some View {
        let fullScaleView = VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text("Full scale").font(.system(.caption, design: .default).weight(.medium)).foregroundColor(theme.dieTextPrimary)
                Text("0\u{2013}100%").font(SilicaTypography.microMono).foregroundColor(theme.dieTextMuted)
                Spacer(minLength: 0)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2, style: .continuous).fill(theme.dieTrackFill).frame(height: 6)
                    RoundedRectangle(cornerRadius: 2, style: .continuous)
                        .fill(LinearGradient(colors: [theme.euvCyan, theme.roofVerified, theme.duneOchre], startPoint: .leading, endPoint: .trailing))
                        .frame(width: max(1, geo.size.width) * metrics.clampedFullFraction, height: 6)
                        .animation(reduceMotion ? nil : .spring(response: 0.45, dampingFraction: 0.82), value: metrics.clampedFullFraction)
                    Canvas { ctx, size in
                        for step in 1..<20 {
                            ctx.fill(Path(CGRect(x: size.width * (Double(step) / 20.0) - 0.5, y: 0, width: 1.0, height: size.height)), with: .color(theme.onAccent))
                        }
                    }.frame(height: 6)
                }
            }.frame(height: 6)
            HStack {
                Text("0")
                Spacer()
                Text("50")
                Spacer()
                Text("100%")
            }.font(SilicaTypography.microMono).foregroundColor(theme.dieTextMuted)
        }
        let vernierView = VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("Vernier").font(.system(.caption, design: .default).weight(.medium)).foregroundColor(theme.dieTextPrimary)
                Text("98\u{2013}100% \u{00B7} 50\u{00D7}").font(SilicaTypography.microMono).foregroundColor(theme.dieTextMuted)
                Spacer()
                Text(String(format: "%.1f%%", percent)).font(SilicaTypography.captionMono.weight(.semibold)).foregroundColor(theme.accentBright)
            }
            VernierRulerCanvas(fraction: metrics.vernierFraction)
                .frame(height: 24)
                .animation(reduceMotion ? nil : .spring(response: 0.45, dampingFraction: 0.82), value: metrics.vernierFraction)
            HStack {
                Text("98")
                Spacer()
                Text("floor 99.0")
                Spacer()
                Text("goal 99.9").foregroundColor(theme.accentBright)
            }.font(SilicaTypography.microMono).foregroundColor(theme.dieTextMuted)
        }
        return ViewThatFits(in: .horizontal) {
            HStack(alignment: .center, spacing: 18) {
                fullScaleView.frame(minWidth: 180, maxWidth: 260)
                Rectangle().fill(theme.dieDivider).frame(width: 1, height: 54)
                vernierView.frame(minWidth: 280, maxWidth: .infinity)
            }
            VStack(alignment: .leading, spacing: 12) {
                fullScaleView
                Divider().overlay(theme.dieDivider)
                vernierView
            }
        }
        .padding(.horizontal, 16).padding(.vertical, 14)
        .background(LinearGradient(colors: [theme.diePanelTop, theme.diePanelBottom], startPoint: .top, endPoint: .bottom))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Memory roof \(String(format: "%.1f", percent)) percent. Full scale 0 to 100 percent. Magnified vernier 98 to 100 percent. Floor 99.0 percent. Goal 99.9 percent.")
    }

    private func referenceFooter(theme: SilicaTheme) -> some View {
        HStack {
            Text(metrics.deviceName).foregroundColor(theme.dieTextSecondary)
            Spacer()
            Text(metrics.dramReferenceGBs.map { String(format: "DRAM roof %.1f GB/s", $0) } ?? "Roof calibration required")
                .foregroundColor(theme.dieTextMuted)
        }
        .font(SilicaTypography.captionMono)
        .padding(.horizontal, 16).padding(.vertical, 12)
        .background(LinearGradient(colors: [theme.diePanelTop, theme.diePanelBottom], startPoint: .top, endPoint: .bottom))
    }
}

private struct RoofArcShape: Shape {
    var fraction: Double
    var animatableData: Double {
        get { fraction }
        set { fraction = newValue }
    }
    func path(in rect: CGRect) -> Path {
        let r = min(rect.width, rect.height) * 0.39
        var path = Path()
        path.addArc(center: CGPoint(x: rect.midX, y: rect.midY), radius: r, startAngle: .degrees(135), endAngle: .degrees(135 + 270 * max(0.0, min(1.0, fraction))), clockwise: false)
        return path
    }
}

private struct VernierRulerCanvas: View, Animatable {
    nonisolated var fraction: Double
    @Environment(\.colorScheme) private var colorScheme
    nonisolated var animatableData: Double {
        get { fraction }
        set { fraction = newValue }
    }
    var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        Canvas { ctx, size in
            let w = max(1.0, size.width)
            let baseY = 4.0
            ctx.fill(Path(CGRect(x: 0, y: baseY, width: w, height: 1.0)), with: .color(theme.textMuted))
            let total = SiliconRoofMetrics.vernierTickCount
            for i in 0..<total {
                let x = w * (Double(i) / Double(total - 1))
                let (h, col): (Double, Color) = i == SiliconRoofMetrics.goalTickIndex ? (17, theme.accentBright)
                    : i == SiliconRoofMetrics.floorTickIndex ? (14, theme.roofVerified)
                    : i % 20 == 0 ? (13, theme.textPrimary)
                    : i % 4 == 0 ? (8, theme.textMuted) : (4, theme.lineStrong)
                ctx.fill(Path(CGRect(x: x - 0.5, y: baseY, width: 1.0, height: h)), with: .color(col))
            }
            let clamped = max(0.0, min(1.0, fraction))
            let markX = w * clamped
            ctx.fill(Path(CGRect(x: markX - 1.0, y: 0, width: 2.0, height: size.height)), with: .color(theme.euvCyan))
            if clamped > 0.005 && clamped < 0.995 {
                let cx = max(5.0, min(w - 5.0, markX))
                var chevron = Path()
                chevron.move(to: CGPoint(x: cx - 4.5, y: 0))
                chevron.addLine(to: CGPoint(x: cx + 4.5, y: 0))
                chevron.addLine(to: CGPoint(x: cx, y: 5.5))
                chevron.closeSubpath()
                ctx.fill(chevron, with: .color(theme.euvCyan))
            }
        }
    }
}
#endif
