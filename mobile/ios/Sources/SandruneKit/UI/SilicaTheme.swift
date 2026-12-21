import Foundation

#if canImport(SwiftUI)
import SwiftUI
#endif

#if canImport(UIKit)
import UIKit
#endif

/// Appearance override for the Pale Silica Dunes & Kyanite Photolithography v6.2 mobile visual system.
public enum SilicaAppearance: String, CaseIterable, Identifiable, Sendable {
    case system
    case dark
    case light

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .system: return "System"
        case .dark: return "Dark"
        case .light: return "Light"
        }
    }

    #if canImport(SwiftUI)
    public var colorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .dark: return .dark
        case .light: return .light
        }
    }
    #endif
}

/// Canonical hex design tokens shared between iOS (SwiftUI) and Android (Jetpack Compose).
/// Dark Obsidian-Silica and Light Sunlit Desert Erg palettes for Pale Silica Dunes & Kyanite Photolithography v6.2.
public struct SilicaHexPalette: Equatable, Sendable {
    public let backgroundHex: String
    public let surfaceHex: String
    public let surfaceHiHex: String
    public let surfaceWellHex: String
    public let textPrimaryHex: String
    public let textMutedHex: String
    public let borderHairlineHex: String
    public let lineStrongHex: String
    public let accentCopperHex: String
    public let accentBrightHex: String
    public let sandGoldHex: String
    public let euvCyanHex: String
    public let roofVerifiedHex: String
    public let criticalRedHex: String
    public let onAccentHex: String
    public let textSecondaryHex: String
    public let dieBackgroundHex: String
    public let dieTextPrimaryHex: String
    public let dieTextSecondaryHex: String
    public let dieTextMutedHex: String
    public let diePanelTopHex: String
    public let diePanelBottomHex: String
    public let dieDividerHex: String
    public let dieTrackFillHex: String
    public let slcAmberHex: String
    public let slcBadgeTextHex: String
    public let duneCreamHex: String
    public let duneOchreHex: String
    public let duneUmberHex: String
    public let focusRingHex: String
    public let copperSoftAlpha: Double
    public let euvCyanSoftAlpha: Double
    public let roofOkSoftAlpha: Double
    public let faultSoftAlpha: Double
    public let goldSoftAlpha: Double
    public let lineSoftAlpha: Double

    public static let dark = SilicaHexPalette(
        backgroundHex: "#0B0E12",
        surfaceHex: "#11161D",
        surfaceHiHex: "#18202A",
        surfaceWellHex: "#070A0D",
        textPrimaryHex: "#F4EFE2",
        textMutedHex: "#AAB6C2",
        borderHairlineHex: "#212C38",
        lineStrongHex: "#344659",
        accentCopperHex: "#EADBB8",
        accentBrightHex: "#DFC896",
        sandGoldHex: "#DFC896",
        euvCyanHex: "#4BC2D6",
        roofVerifiedHex: "#56D6B4",
        criticalRedHex: "#F26B7A",
        onAccentHex: "#0B0E12",
        textSecondaryHex: "#AAB6C2",
        dieBackgroundHex: "#070A0D",
        dieTextPrimaryHex: "#F4EFE2",
        dieTextSecondaryHex: "#AAB6C2",
        dieTextMutedHex: "#AAB6C2",
        diePanelTopHex: "#18202A",
        diePanelBottomHex: "#070A0D",
        dieDividerHex: "#212C38",
        dieTrackFillHex: "#344659",
        slcAmberHex: "#DFC896",
        slcBadgeTextHex: "#DFC896",
        duneCreamHex: "#EADBB8",
        duneOchreHex: "#CBE84E",
        duneUmberHex: "#18202A",
        focusRingHex: "#F4EFE2",
        copperSoftAlpha: 0.16,
        euvCyanSoftAlpha: 0.14,
        roofOkSoftAlpha: 0.16,
        faultSoftAlpha: 0.16,
        goldSoftAlpha: 0.16,
        lineSoftAlpha: 0.16
    )

    public static let light = SilicaHexPalette(
        backgroundHex: "#F5F1E6",
        surfaceHex: "#FAF8F1",
        surfaceHiHex: "#E1DAC7",
        surfaceWellHex: "#EAE4D4",
        textPrimaryHex: "#12171D",
        textMutedHex: "#3C4752",
        borderHairlineHex: "#CFC6B2",
        lineStrongHex: "#9C927E",
        accentCopperHex: "#09586B",
        accentBrightHex: "#08634B",
        sandGoldHex: "#425900",
        euvCyanHex: "#09586B",
        roofVerifiedHex: "#08634B",
        criticalRedHex: "#B4233C",
        onAccentHex: "#FAF8F1",
        textSecondaryHex: "#3C4752",
        dieBackgroundHex: "#FAF8F1",
        dieTextPrimaryHex: "#12171D",
        dieTextSecondaryHex: "#3C4752",
        dieTextMutedHex: "#3C4752",
        diePanelTopHex: "#FAF8F1",
        diePanelBottomHex: "#EAE4D4",
        dieDividerHex: "#CFC6B2",
        dieTrackFillHex: "#9C927E",
        slcAmberHex: "#425900",
        slcBadgeTextHex: "#425900",
        duneCreamHex: "#EADBB8",
        duneOchreHex: "#425900",
        duneUmberHex: "#18202A",
        focusRingHex: "#12171D",
        copperSoftAlpha: 0.12,
        euvCyanSoftAlpha: 0.12,
        roofOkSoftAlpha: 0.12,
        faultSoftAlpha: 0.12,
        goldSoftAlpha: 0.12,
        lineSoftAlpha: 0.12
    )
}

#if canImport(SwiftUI)
public extension Color {
    /// Parses a 6-digit RGB hex string (with or without leading `#`) into a SwiftUI Color.
    init(silicaHex hex: String, opacity: Double = 1.0) {
        let cleaned = hex.trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
        var value: UInt64 = 0
        Scanner(string: cleaned).scanHexInt64(&value)
        let r = Double((value >> 16) & 0xFF) / 255.0
        let g = Double((value >> 8) & 0xFF) / 255.0
        let b = Double(value & 0xFF) / 255.0
        self.init(.sRGB, red: r, green: g, blue: b, opacity: opacity)
    }
}

/// Adaptive SwiftUI theme palette resolved from the active ColorScheme.
public struct SilicaTheme: Sendable {
    public let isDark: Bool
    public let hex: SilicaHexPalette

    public init(colorScheme: ColorScheme) {
        self.isDark = (colorScheme == .dark)
        self.hex = isDark ? .dark : .light
    }

    public var background: Color { Color(silicaHex: hex.backgroundHex) }
    public var surface: Color { Color(silicaHex: hex.surfaceHex) }
    public var surfaceHi: Color { Color(silicaHex: hex.surfaceHiHex) }
    public var surfaceWell: Color { Color(silicaHex: hex.surfaceWellHex) }
    public var textPrimary: Color { Color(silicaHex: hex.textPrimaryHex) }
    public var textMuted: Color { Color(silicaHex: hex.textMutedHex) }
    public var borderHairline: Color { Color(silicaHex: hex.borderHairlineHex) }
    public var lineStrong: Color { Color(silicaHex: hex.lineStrongHex) }
    public var accentCopper: Color { Color(silicaHex: hex.accentCopperHex) }
    public var accentBright: Color { Color(silicaHex: hex.accentBrightHex) }
    public var sandGold: Color { Color(silicaHex: hex.sandGoldHex) }
    public var euvCyan: Color { Color(silicaHex: hex.euvCyanHex) }
    public var roofVerified: Color { Color(silicaHex: hex.roofVerifiedHex) }
    public var criticalRed: Color { Color(silicaHex: hex.criticalRedHex) }
    public var onAccent: Color { Color(silicaHex: hex.onAccentHex) }
    public var textSecondary: Color { Color(silicaHex: hex.textSecondaryHex) }
    public var dieBackground: Color { Color(silicaHex: hex.dieBackgroundHex) }
    public var dieTextPrimary: Color { Color(silicaHex: hex.dieTextPrimaryHex) }
    public var dieTextSecondary: Color { Color(silicaHex: hex.dieTextSecondaryHex) }
    public var dieTextMuted: Color { Color(silicaHex: hex.dieTextMutedHex) }
    public var diePanelTop: Color { Color(silicaHex: hex.diePanelTopHex) }
    public var diePanelBottom: Color { Color(silicaHex: hex.diePanelBottomHex) }
    public var dieDivider: Color { Color(silicaHex: hex.dieDividerHex) }
    public var dieTrackFill: Color { Color(silicaHex: hex.dieTrackFillHex) }
    public var slcAmber: Color { Color(silicaHex: hex.slcAmberHex) }
    public var slcBadgeText: Color { Color(silicaHex: hex.slcBadgeTextHex) }
    public var duneCream: Color { Color(silicaHex: hex.duneCreamHex) }
    public var duneOchre: Color { Color(silicaHex: hex.duneOchreHex) }
    public var duneUmber: Color { Color(silicaHex: hex.duneUmberHex) }
    public var focusRing: Color { Color(silicaHex: hex.focusRingHex) }
    public var copperSoft: Color { accentCopper.opacity(hex.copperSoftAlpha) }
    public var euvCyanSoft: Color { euvCyan.opacity(hex.euvCyanSoftAlpha) }
    public var roofOkSoft: Color { roofVerified.opacity(hex.roofOkSoftAlpha) }
    public var faultSoft: Color { criticalRed.opacity(hex.faultSoftAlpha) }
    public var goldSoft: Color { sandGold.opacity(hex.goldSoftAlpha) }
    public var lineSoft: Color { lineStrong.opacity(hex.lineSoftAlpha) }
}

/// Dynamic Type-compatible Pale Silica Dunes & Kyanite Photolithography v6.2 typography helpers.
/// Monospace architectural display & wordmark headings paired with clean humanist sans body prose.
public enum SilicaTypography {
    public static let displayReading = Font.system(.largeTitle, design: .monospaced).weight(.semibold).monospacedDigit()
    public static let heroReading = Font.system(size: 46, weight: .bold, design: .monospaced).monospacedDigit()
    public static let sectionHeader = Font.system(.title3, design: .monospaced).weight(.bold)
    public static let cardTitle = Font.system(.headline, design: .monospaced).weight(.semibold)
    public static let body = Font.system(.body, design: .default)
    public static let caption = Font.system(.caption, design: .default)
    public static let telemetryValue = Font.system(.title3, design: .monospaced).weight(.semibold).monospacedDigit()
    public static let telemetryMono = Font.system(.subheadline, design: .monospaced).monospacedDigit()
    public static let captionMono = Font.system(.caption, design: .monospaced).monospacedDigit()
    public static let microMono = Font.system(.caption2, design: .monospaced).monospacedDigit()
}

/// Calm Kyanite Dichroic Obsidian / Sun-Bleached Silica Gypsum substrate (0% idle CPU, matches website canvas).
public struct SilicaAsciiBackground: View {
    @Environment(\.colorScheme) private var colorScheme

    public init() {}

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        ZStack {
            theme.background
            Canvas { ctx, size in
                let pitch: CGFloat = 96
                let cols = max(1, Int(ceil(size.width / pitch)))
                let rows = max(1, Int(ceil(size.height / pitch)))
                let tickCol = theme.borderHairline.opacity(theme.isDark ? 0.32 : 0.42)
                var marks = Path()
                for r in 1..<rows {
                    let cy = CGFloat(r) * pitch
                    for c in 1..<cols {
                        let cx = CGFloat(c) * pitch
                        marks.move(to: CGPoint(x: cx - 3, y: cy))
                        marks.addLine(to: CGPoint(x: cx + 3, y: cy))
                        marks.move(to: CGPoint(x: cx, y: cy - 3))
                        marks.addLine(to: CGPoint(x: cx, y: cy + 3))
                    }
                }
                ctx.stroke(marks, with: .color(tickCol), lineWidth: 0.75)
            }
        }
        .ignoresSafeArea()
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

/// Architectural numbered hairline section header (`// TITLE -------- TAG`) aligned with sandrunes-site.
public struct SilicaAsciiHeaderRail: View {
    @Environment(\.colorScheme) private var colorScheme
    public let title: String
    public let rightTag: String?

    public init(title: String, rightTag: String? = nil) {
        self.title = title
        self.rightTag = rightTag
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        HStack(spacing: 8) {
            Text("// \(title.uppercased())")
                .font(SilicaTypography.microMono.weight(.bold))
                .tracking(0.8)
                .foregroundColor(theme.euvCyan)
                .lineLimit(1)
            Rectangle()
                .fill(theme.borderHairline)
                .frame(height: 1)
                .frame(maxWidth: .infinity)
            if let tag = rightTag, !tag.isEmpty {
                Text(tag.uppercased())
                    .font(SilicaTypography.microMono.weight(.semibold))
                    .tracking(0.6)
                    .foregroundColor(theme.roofVerified)
                    .lineLimit(1)
            }
        }
        .accessibilityHidden(true)
    }
}

private struct SilicaAsciiCornerOverlay: View {
    let borderColor: Color
    let cornerColor: Color
    let cornerRadius: CGFloat

    init(borderColor: Color, cornerColor: Color, cornerRadius: CGFloat = 10) {
        self.borderColor = borderColor
        self.cornerColor = cornerColor
        self.cornerRadius = cornerRadius
    }

    var body: some View {
        RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
            .strokeBorder(borderColor, lineWidth: 1)
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(cornerColor.opacity(0.22), lineWidth: 0.5)
            )
            .allowsHitTesting(false)
            .accessibilityHidden(true)
    }
}

private struct SilicaCardModifier: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme
    let cornerRadius: CGFloat

    func body(content: Content) -> some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        let r = min(cornerRadius, 10)
        content
            .background(
                RoundedRectangle(cornerRadius: r, style: .continuous)
                    .fill(theme.surface)
            )
            .clipShape(RoundedRectangle(cornerRadius: r, style: .continuous))
            .overlay(
                SilicaAsciiCornerOverlay(
                    borderColor: theme.borderHairline,
                    cornerColor: theme.lineStrong,
                    cornerRadius: r
                )
            )
    }
}

private struct SilicaHairlineBorderModifier: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme
    let cornerRadius: CGFloat

    func body(content: Content) -> some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        let r = min(cornerRadius, 10)
        content
            .clipShape(RoundedRectangle(cornerRadius: r, style: .continuous))
            .overlay(
                SilicaAsciiCornerOverlay(
                    borderColor: theme.borderHairline,
                    cornerColor: theme.lineStrong,
                    cornerRadius: r
                )
            )
    }
}

private struct SilicaInstrumentWellModifier: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme
    let cornerRadius: CGFloat

    func body(content: Content) -> some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        let r = min(cornerRadius, 8)
        content
            .background(
                RoundedRectangle(cornerRadius: r, style: .continuous)
                    .fill(theme.surfaceWell)
            )
            .clipShape(RoundedRectangle(cornerRadius: r, style: .continuous))
            .overlay(
                SilicaAsciiCornerOverlay(
                    borderColor: theme.borderHairline,
                    cornerColor: theme.euvCyan,
                    cornerRadius: r
                )
            )
    }
}

public extension View {
    func silicaCard(cornerRadius: CGFloat = 14) -> some View {
        modifier(SilicaCardModifier(cornerRadius: cornerRadius))
    }

    func silicaHairlineBorder(cornerRadius: CGFloat = 12) -> some View {
        modifier(SilicaHairlineBorderModifier(cornerRadius: cornerRadius))
    }

    func silicaInstrumentWell(cornerRadius: CGFloat = 12) -> some View {
        modifier(SilicaInstrumentWellModifier(cornerRadius: cornerRadius))
    }
}

/// Tactile feedback helpers for iOS mode switching and model loading.
public enum SilicaHaptics {
    @MainActor
    public static func selectionChanged() {
        #if canImport(UIKit) && !os(watchOS)
        let generator = UISelectionFeedbackGenerator()
        generator.prepare()
        generator.selectionChanged()
        #endif
    }

    @MainActor
    public static func lightImpact() {
        #if canImport(UIKit) && !os(watchOS)
        let generator = UIImpactFeedbackGenerator(style: .light)
        generator.prepare()
        generator.impactOccurred()
        #endif
    }

    @MainActor
    public static func notifySuccess() {
        #if canImport(UIKit) && !os(watchOS)
        let generator = UINotificationFeedbackGenerator()
        generator.prepare()
        generator.notificationOccurred(.success)
        #endif
    }

    @MainActor
    public static func notifyWarning() {
        #if canImport(UIKit) && !os(watchOS)
        let generator = UINotificationFeedbackGenerator()
        generator.prepare()
        generator.notificationOccurred(.warning)
        #endif
    }
}
#endif
