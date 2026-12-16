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
        if let pct = roofPercent {
            let pctText = String(format: "%.1f", pct)
            let bwText = bandwidthGBs.map { String(format: ", %.1f gigabytes per second", $0) } ?? ""
            let tpsText = tokensPerSecond.map { String(format: ", %.1f tokens per second", $0) } ?? ""
            let pathText = isSLCCacheAssisted ? "System-level cache assisted." : "Direct DRAM path."
            return "Memory roof \(pctText) percent on \(deviceName) \(kernelName)\(bwText)\(tpsText). \(pathText) Full range 0 to 100 percent. Magnified vernier 98 to 100 percent. Floor 99.0 percent. Goal 99.9 percent. Thermal state \(thermalLevel.label)."
        }
        let bwText = bandwidthGBs.map { String(format: "%.1f gigabytes per second", $0) } ?? "Bandwidth unavailable"
        let pathText = isSLCCacheAssisted ? "Effective rate assisted by system-level cache." : "Direct DRAM path."
        return "Bandwidth \(bwText) on \(deviceName) \(kernelName). \(pathText) Thermal state \(thermalLevel.label)."
    }
}

#if canImport(SwiftUI)
/// Flagship Silica Reticle v4.1 silicon roof telemetry card with Chladni backdrop and 98-100% vernier.
public struct SiliconRoofGaugeView: View {
    public let metrics: SiliconRoofMetrics
    @Binding public var waveModeIndex: Int

    @Environment(\.colorScheme) private var colorScheme

    public init(metrics: SiliconRoofMetrics, waveModeIndex: Binding<Int>) {
        self.metrics = metrics
        self._waveModeIndex = waveModeIndex
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)

        VStack(spacing: 0) {
            ZStack(alignment: .leading) {
                ChladniWaveView(
                    modeIndex: $waveModeIndex,
                    roofPercent: metrics.roofPercent,
                    isInteractive: true
                )
                .frame(height: 178)

                readingOverlay(theme: theme)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 14)
                    .allowsHitTesting(false)
            }
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

            Divider()
                .overlay(theme.dieDivider)

            if let pct = metrics.roofPercent {
                dualScaleFooter(percent: pct, theme: theme)
            } else {
                referenceFooter(theme: theme)
            }
        }
        .background(theme.dieBackground)
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(theme.borderHairline, lineWidth: 1)
        )
        .accessibilityElement(children: .contain)
    }

    private func readingOverlay(theme: SilicaTheme) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Circle()
                    .fill(statusDotColor(theme: theme))
                    .frame(width: 7, height: 7)
                    .shadow(color: statusDotColor(theme: theme).opacity(0.65), radius: 4)

                Text(metrics.roofPercent != nil ? "MEMORY ROOF" : "BANDWIDTH")
                    .font(SilicaTypography.microMono.weight(.semibold))
                    .tracking(1.1)
                    .foregroundColor(theme.dieTextSecondary)

                memoryPathPill(theme: theme)

                thermalPill(theme: theme)
            }

            HStack(alignment: .firstTextBaseline, spacing: 4) {
                if let pct = metrics.roofPercent {
                    Text(String(format: "%.1f", pct))
                        .font(SilicaTypography.heroReading)
                        .foregroundColor(theme.dieTextPrimary)
                    Text("%")
                        .font(.system(size: 22, weight: .medium, design: .monospaced))
                        .foregroundColor(Color(silicaHex: "#F5A15E"))
                } else if let bw = metrics.bandwidthGBs {
                    Text(String(format: "%.1f", bw))
                        .font(.system(size: 40, weight: .regular, design: .default).monospacedDigit())
                        .foregroundColor(theme.dieTextPrimary)
                    Text("GB/s")
                        .font(.system(size: 16, weight: .medium, design: .monospaced))
                        .foregroundColor(Color(silicaHex: "#F5A15E"))
                } else {
                    Text("--")
                        .font(SilicaTypography.heroReading)
                        .foregroundColor(theme.dieTextMuted)
                }
            }

            HStack(spacing: 6) {
                Text(metrics.deviceName)
                Text("\u{00B7}")
                    .foregroundColor(Color(silicaHex: "#958877"))
                Text(metrics.kernelName)
            }
            .font(SilicaTypography.captionMono)
            .foregroundColor(theme.dieTextSecondary)

            Text(rateSummaryLine)
                .font(SilicaTypography.microMono)
                .foregroundColor(theme.dieTextMuted)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(metrics.accessibilitySummary)
    }

    private var rateSummaryLine: String {
        var parts: [String] = []
        if let bw = metrics.bandwidthGBs {
            parts.append(String(format: "%.1f GB/s", bw))
        }
        if let tps = metrics.tokensPerSecond {
            parts.append(String(format: "%.1f t/s", tps))
        }
        if metrics.isSLCCacheAssisted {
            parts.append("Effective *SLC")
        }
        parts.append(metrics.backendLabel)
        return parts.joined(separator: " \u{00B7} ")
    }

    private func statusDotColor(theme: SilicaTheme) -> Color {
        switch metrics.verdict {
        case .goalReached, .floorCleared:
            return Color(silicaHex: SilicaHexPalette.dark.roofVerifiedHex)
        case .cacheAssisted:
            return Color(silicaHex: SilicaHexPalette.dark.slcAmberHex)
        case .belowFloor, .roofUnavailable:
            return Color(silicaHex: "#FF994C")
        }
    }

    private func memoryPathPill(theme: SilicaTheme) -> some View {
        let isSLC = metrics.isSLCCacheAssisted
        let tint = isSLC
            ? Color(silicaHex: SilicaHexPalette.dark.slcAmberHex)
            : Color(silicaHex: SilicaHexPalette.dark.roofVerifiedHex)

        return Text(metrics.memoryPathBadge)
            .font(SilicaTypography.microMono.weight(.semibold))
            .foregroundColor(tint)
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(tint.opacity(0.16))
            .clipShape(Capsule())
            .overlay(
                Capsule()
                    .strokeBorder(tint.opacity(0.45), lineWidth: 0.8)
            )
    }

    private func thermalPill(theme: SilicaTheme) -> some View {
        let tint: Color
        switch metrics.thermalLevel {
        case .nominal:
            tint = Color(silicaHex: "#BCBAB5")
        case .fair:
            tint = Color(silicaHex: SilicaHexPalette.dark.slcAmberHex)
        case .serious, .critical:
            tint = Color(silicaHex: "#E2635B")
        }

        return Text(metrics.thermalLevel.label)
            .font(SilicaTypography.microMono)
            .foregroundColor(tint)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Color.white.opacity(0.06))
            .clipShape(Capsule())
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
                                        Color(silicaHex: "#B9612F"),
                                        Color(silicaHex: "#FFB772")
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
                                ctx.fill(Path(tickRect), with: .color(Color(silicaHex: "#171718")))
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
                        .foregroundColor(Color(silicaHex: "#FFB46D"))
                }

                VernierRulerCanvas(fraction: metrics.vernierFraction)
                    .frame(height: 24)

                HStack {
                    Text("98")
                    Spacer()
                    Text("floor 99.0")
                    Spacer()
                    Text("goal 99.9")
                        .foregroundColor(Color(silicaHex: "#FFC18C"))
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

    var body: some View {
        Canvas { context, size in
            let width = max(1.0, size.width)
            let baselineY: Double = 4.0

            // Top ruler hairline.
            let lineRect = CGRect(x: 0, y: baselineY, width: width, height: 1.0)
            context.fill(Path(lineRect), with: .color(Color(silicaHex: "#B1A99C")))

            // 81 precision vernier ticks across 98.0..100.0%.
            let total = SiliconRoofMetrics.vernierTickCount
            for i in 0..<total {
                let x = width * (Double(i) / Double(total - 1))
                let tickHeight: Double
                let tickColor: Color

                if i == SiliconRoofMetrics.goalTickIndex {
                    tickHeight = 17.0
                    tickColor = Color(silicaHex: "#FFAD67")
                } else if i == SiliconRoofMetrics.floorTickIndex {
                    tickHeight = 14.0
                    tickColor = Color(silicaHex: SilicaHexPalette.dark.roofVerifiedHex)
                } else if i % 20 == 0 {
                    tickHeight = 13.0
                    tickColor = Color(silicaHex: "#F0EDE6")
                } else if i % 4 == 0 {
                    tickHeight = 8.0
                    tickColor = Color(silicaHex: "#B6B0A7")
                } else {
                    tickHeight = 4.0
                    tickColor = Color(silicaHex: "#77746E")
                }

                let tick = CGRect(x: x - 0.5, y: baselineY, width: 1.0, height: tickHeight)
                context.fill(Path(tick), with: .color(tickColor))
            }

            // Live copper indicator needle + top chevron.
            let clamped = max(0.0, min(1.0, fraction))
            let markX = width * clamped
            let needleRect = CGRect(x: markX - 1.0, y: 0, width: 2.0, height: size.height)
            context.fill(Path(needleRect), with: .color(Color(silicaHex: "#FFA05A")))

            if clamped > 0.005 && clamped < 0.995 {
                let cx = max(5.0, min(width - 5.0, markX))
                var chevron = Path()
                chevron.move(to: CGPoint(x: cx - 4.5, y: 0))
                chevron.addLine(to: CGPoint(x: cx + 4.5, y: 0))
                chevron.addLine(to: CGPoint(x: cx, y: 5.5))
                chevron.closeSubpath()
                context.fill(Path(chevron), with: .color(Color(silicaHex: "#FFAB63")))
            }
        }
    }
}
#endif
