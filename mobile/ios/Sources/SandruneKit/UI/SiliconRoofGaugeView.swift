import Foundation

#if canImport(SwiftUI)
import SwiftUI
#endif

/// Thermal state summary mapped cleanly from ProcessInfo.ThermalState.
public enum SandruneThermalLevel: String, Equatable, Sendable {
    case nominal
    case fair
    case serious
    case critical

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

/// Evaluation verdict for the SandRunes 99.0% floor and 99.9% roof goal.
public enum SiliconRoofVerdict: String, Equatable, Sendable {
    case belowFloor = "Below floor"
    case floorCleared = "Floor cleared"
    case goalReached = "Goal reached"
    case cacheAssisted = "Effective *SLC"
    case roofUnavailable = "Roof unavailable"
}

/// Pure telemetry math for the dual-scale Silicon Roof gauge (0-100% + 98-100% vernier).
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

    public init(
        deviceName: String,
        kernelName: String,
        backendLabel: String = "Metal",
        roofPercent: Double?,
        bandwidthGBs: Double?,
        dramReferenceGBs: Double? = nil,
        tokensPerSecond: Double? = nil,
        isSLCCacheAssisted: Bool = false,
        thermalLevel: SandruneThermalLevel = .nominal
    ) {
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

    public var clampedFullFraction: Double {
        guard let pct = roofPercent else { return 0.0 }
        return max(0.0, min(1.0, pct / 100.0))
    }

    /// Normalized needle position across the 50x magnified 98.0-100.0% vernier range.
    public var vernierFraction: Double {
        guard let pct = roofPercent else { return 0.0 }
        let span = Self.vernierMaxPercent - Self.vernierMinPercent
        return max(0.0, min(1.0, (pct - Self.vernierMinPercent) / span))
    }

    public var marginAboveFloor: Double? {
        guard let pct = roofPercent else { return nil }
        return pct - Self.floorPercent
    }

    public var marginToGoal: Double? {
        guard let pct = roofPercent else { return nil }
        return Self.goalPercent - pct
    }

    public var memoryPathBadge: String {
        isSLCCacheAssisted ? "*SLC" : "DRAM"
    }

    public var verdict: SiliconRoofVerdict {
        if isSLCCacheAssisted {
            return .cacheAssisted
        }
        guard let pct = roofPercent else {
            return .roofUnavailable
        }
        if pct >= Self.goalPercent {
            return .goalReached
        }
        if pct >= Self.floorPercent {
            return .floorCleared
        }
        return .belowFloor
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
/// Flagship Silica Reticle v6.0 silicon roof telemetry card with Chladni backdrop and 98-100% vernier.
public struct SiliconRoofGaugeView: View {
    public let metrics: SiliconRoofMetrics
    public let waveMode: ChladniMode

    @Environment(\.colorScheme) private var colorScheme

    public init(metrics: SiliconRoofMetrics, waveMode: ChladniMode) {
        self.metrics = metrics
        self.waveMode = waveMode
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)

        VStack(spacing: 0) {
            GeometryReader { geo in
                HStack(spacing: 0) {
                    VStack(spacing: 0) {
                        ZStack {
                            Canvas { ctx, size in
                                let c = CGPoint(x: size.width/2, y: size.height/2)
                                let r = min(size.width, size.height) * 0.39
                                func arc(_ fraction: Double, _ color: Color) {
                                    var path = Path()
                                    path.addArc(center: c, radius: r, startAngle: .degrees(135),
                                                endAngle: .degrees(135 + 270 * fraction), clockwise: false)
                                    ctx.stroke(path, with: .color(color), lineWidth: r * 0.105)
                                }
                                arc(1, theme.dieTrackFill)
                                if metrics.clampedFullFraction > 0 { arc(metrics.clampedFullFraction, theme.accentCopper) }
                                for i in 0..<12 {
                                    let angle = (135 + CGFloat(i) * 270 / 11) * CGFloat.pi / 180
                                    func point(_ scale: CGFloat) -> CGPoint {
                                        CGPoint(x: c.x + cos(angle)*r*scale, y: c.y + sin(angle)*r*scale)
                                    }
                                    var tick = Path()
                                    tick.move(to: point(1.1))
                                    tick.addLine(to: point(i % 3 == 0 ? 1.22 : 1.16))
                                    ctx.stroke(tick, with: .color(theme.dieTextMuted), lineWidth: 1)
                                }
                            }
                            VStack(spacing: 2) {
                                Text(metrics.roofPercent.map { String(format: "%.1f%%", $0) } ?? "--%")
                                    .font(SilicaTypography.telemetryValue).foregroundColor(theme.textPrimary)
                                Text(metrics.bandwidthGBs.map { String(format: "%.1f GB/s", $0) } ?? "-- GB/s")
                                    .font(SilicaTypography.microMono).foregroundColor(theme.roofVerified)
                            }
                            .lineLimit(1).minimumScaleFactor(0.6).frame(width: geo.size.width * 0.28)
                        }
                        .frame(height: 132)
                        Text(metrics.memoryPathBadge).font(SilicaTypography.captionMono).foregroundColor(theme.euvCyan)
                        Text(metrics.verdict.rawValue).font(SilicaTypography.microMono).foregroundColor(theme.textMuted)
                        if let rate = metrics.tokensPerSecond {
                            Text(String(format: "%.1f t/s", rate))
                                .font(SilicaTypography.microMono).foregroundColor(theme.roofVerified)
                        }
                        Spacer(minLength: 0)
                    }
                    .frame(width: geo.size.width * 0.42)
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel(metrics.accessibilitySummary)
                    Canvas { ctx, size in
                        for i in 0..<6 {
                            let tint = i % 2 == 0 ? theme.euvCyan : theme.accentCopper
                            let y = size.height * CGFloat(i+1) / 7
                            let d = min(5, size.width / 4)
                            let end = y + (i % 2 == 0 ? -d : d)
                            var path = Path()
                            path.move(to: CGPoint(x: 0, y: y))
                            path.addLine(to: CGPoint(x: (size.width-d)/2, y: y))
                            path.addLine(to: CGPoint(x: (size.width+d)/2, y: end))
                            path.addLine(to: CGPoint(x: size.width, y: end))
                            ctx.stroke(path, with: .color(tint.opacity(0.55)), lineWidth: 1)
                            for pad in [CGPoint(x: 0, y: y), CGPoint(x: size.width, y: end)] {
                                ctx.fill(Path(ellipseIn: CGRect(x: pad.x-2, y: pad.y-2, width: 4, height: 4)), with: .color(tint))
                            }
                        }
                    }
                    .frame(width: geo.size.width * 0.16, height: 132).padding(.bottom, 48)
                    ChladniWaveView(mode: waveMode)
                        .frame(width: geo.size.width * 0.42)
                }
            }
            .frame(height: 180).padding(10)
            Divider()
                .overlay(theme.dieDivider)

            if let pct = metrics.roofPercent {
                dualScaleFooter(percent: pct, theme: theme)
            } else {
                referenceFooter(theme: theme)
            }
        }
        .background(theme.dieBackground)
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(theme.borderHairline, lineWidth: 1)
        )
        .accessibilityElement(children: .contain)
    }

    private func dualScaleFooter(percent: Double, theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            // 0-100% full-range bar with 5% tick segments.
            HStack(spacing: 10) {
                Text("Full scale")
                    .font(.system(.caption, design: .default).weight(.medium))
                    .foregroundColor(theme.dieTextPrimary)
                Text("0\u{2013}100%")
                    .font(SilicaTypography.microMono)
                    .foregroundColor(theme.dieTextMuted)

                GeometryReader { geo in
                    let w = max(1, geo.size.width)
                    let fillW = w * metrics.clampedFullFraction
                    ZStack(alignment: .leading) {
                        RoundedRectangle(cornerRadius: 2, style: .continuous)
                            .fill(theme.dieTrackFill)
                            .frame(height: 6)

                        RoundedRectangle(cornerRadius: 2, style: .continuous)
                            .fill(
                                LinearGradient(
                                    colors: [
                                        theme.accentCopper,
                                        theme.accentBright
                                    ],
                                    startPoint: .leading,
                                    endPoint: .trailing
                                )
                            )
                            .frame(width: fillW, height: 6)

                        Canvas { ctx, size in
                            for step in 1..<20 {
                                let x = size.width * (Double(step) / 20.0)
                                let tickRect = CGRect(x: x - 0.5, y: 0, width: 1.0, height: size.height)
                                ctx.fill(Path(tickRect), with: .color(theme.onAccent))
                            }
                        }
                        .frame(height: 6)
                    }
                }
                .frame(height: 6)
            }

            Divider()
                .overlay(theme.dieDivider)

            // 98-100% 50x magnified Vernier scale with 99.0% floor and 99.9% goal ticks.
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Text("Vernier")
                        .font(.system(.caption, design: .default).weight(.medium))
                        .foregroundColor(theme.dieTextPrimary)
                    Text("98\u{2013}100% \u{00B7} 50\u{00D7}")
                        .font(SilicaTypography.microMono)
                        .foregroundColor(theme.dieTextMuted)
                    Spacer()
                    Text(String(format: "%.1f%%", percent))
                        .font(SilicaTypography.captionMono.weight(.semibold))
                        .foregroundColor(theme.accentBright)
                }

                VernierRulerCanvas(fraction: metrics.vernierFraction)
                    .frame(height: 24)

                HStack {
                    Text("98")
                    Spacer()
                    Text("floor 99.0")
                    Spacer()
                    Text("goal 99.9")
                        .foregroundColor(theme.accentBright)
                }
                .font(SilicaTypography.microMono)
                .foregroundColor(theme.dieTextMuted)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 14)
        .background(
            LinearGradient(
                colors: [theme.diePanelTop, theme.diePanelBottom],
                startPoint: .top,
                endPoint: .bottom
            )
        )
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(
            "Memory roof \(String(format: "%.1f", percent)) percent. Full scale 0 to 100 percent. Magnified vernier 98 to 100 percent. Floor 99.0 percent. Goal 99.9 percent."
        )
    }

    private func referenceFooter(theme: SilicaTheme) -> some View {
        HStack {
            Text(metrics.deviceName)
                .foregroundColor(theme.dieTextSecondary)
            Spacer()
            if let ref = metrics.dramReferenceGBs {
                Text(String(format: "DRAM roof %.1f GB/s", ref))
                    .foregroundColor(theme.dieTextMuted)
            } else {
                Text("Roof calibration required")
                    .foregroundColor(theme.dieTextMuted)
            }
        }
        .font(SilicaTypography.captionMono)
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(
            LinearGradient(
                colors: [theme.diePanelTop, theme.diePanelBottom],
                startPoint: .top,
                endPoint: .bottom
            )
        )
    }
}

private struct VernierRulerCanvas: View {
    let fraction: Double
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        Canvas { context, size in
            let width = max(1.0, size.width)
            let baselineY: Double = 4.0

            // Top ruler hairline.
            let lineRect = CGRect(x: 0, y: baselineY, width: width, height: 1.0)
            context.fill(Path(lineRect), with: .color(theme.textMuted))

            // 81 precision vernier ticks across 98.0..100.0%.
            let total = SiliconRoofMetrics.vernierTickCount
            for i in 0..<total {
                let x = width * (Double(i) / Double(total - 1))
                let tickHeight: Double
                let tickColor: Color

                if i == SiliconRoofMetrics.goalTickIndex {
                    tickHeight = 17.0
                    tickColor = theme.accentBright
                } else if i == SiliconRoofMetrics.floorTickIndex {
                    tickHeight = 14.0
                    tickColor = theme.roofVerified
                } else if i % 20 == 0 {
                    tickHeight = 13.0
                    tickColor = theme.textPrimary
                } else if i % 4 == 0 {
                    tickHeight = 8.0
                    tickColor = theme.textMuted
                } else {
                    tickHeight = 4.0
                    tickColor = theme.lineStrong
                }

                let tick = CGRect(x: x - 0.5, y: baselineY, width: 1.0, height: tickHeight)
                context.fill(Path(tick), with: .color(tickColor))
            }

            // Live copper indicator needle + top chevron.
            let clamped = max(0.0, min(1.0, fraction))
            let markX = width * clamped
            let needleRect = CGRect(x: markX - 1.0, y: 0, width: 2.0, height: size.height)
            context.fill(Path(needleRect), with: .color(theme.accentCopper))

            if clamped > 0.005 && clamped < 0.995 {
                let cx = max(5.0, min(width - 5.0, markX))
                var chevron = Path()
                chevron.move(to: CGPoint(x: cx - 4.5, y: 0))
                chevron.addLine(to: CGPoint(x: cx + 4.5, y: 0))
                chevron.addLine(to: CGPoint(x: cx, y: 5.5))
                chevron.closeSubpath()
                context.fill(chevron, with: .color(theme.accentCopper))
            }
        }
    }
}
#endif
