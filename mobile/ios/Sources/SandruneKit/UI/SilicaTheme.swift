import Foundation

#if canImport(SwiftUI)
import SwiftUI
#endif

#if canImport(UIKit)
import UIKit
#endif

/// Appearance override for the Silica Reticle v6.0 mobile visual system.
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
/// Dark Obsidian-Silica and Light Sunlit Desert Erg palettes for Silica Reticle v6.0.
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
        backgroundHex: "#0D0B09",
        surfaceHex: "#14110E",
        surfaceHiHex: "#1D1814",
        surfaceWellHex: "#090807",
        textPrimaryHex: "#F5EFE4",
        textMutedHex: "#B2A695",
        borderHairlineHex: "#2E2720",
        lineStrongHex: "#50463D",
        accentCopperHex: "#E38B48",
        accentBrightHex: "#FFB770",
        sandGoldHex: "#F2CB78",
        euvCyanHex: "#5FD3D8",
        roofVerifiedHex: "#3DD08F",
        criticalRedHex: "#F06458",
        onAccentHex: "#0D0B09",
        textSecondaryHex: "#B2A695",
        dieBackgroundHex: "#090807",
        dieTextPrimaryHex: "#F5EFE4",
        dieTextSecondaryHex: "#B2A695",
        dieTextMutedHex: "#B2A695",
        diePanelTopHex: "#1D1814",
        diePanelBottomHex: "#090807",
        dieDividerHex: "#2E2720",
        dieTrackFillHex: "#50463D",
        slcAmberHex: "#F2CB78",
        slcBadgeTextHex: "#F2CB78",
        duneCreamHex: "#FFF0C4",
        duneOchreHex: "#B8672B",
        duneUmberHex: "#4D2A15",
        focusRingHex: "#F5EFE4",
        copperSoftAlpha: 0.16,
        euvCyanSoftAlpha: 0.14,
        roofOkSoftAlpha: 0.16,
        faultSoftAlpha: 0.16,
        goldSoftAlpha: 0.16,
        lineSoftAlpha: 0.16
    )

    public static let light = SilicaHexPalette(
        backgroundHex: "#F3ECDF",
        surfaceHex: "#FCF8F0",
        surfaceHiHex: "#EFE6D6",
        surfaceWellHex: "#F7F0E2",
        textPrimaryHex: "#191510",
        textMutedHex: "#4D4339",
        borderHairlineHex: "#D2C5AE",
        lineStrongHex: "#AA987E",
        accentCopperHex: "#9A4617",
        accentBrightHex: "#7D360E",
        sandGoldHex: "#7A510B",
        euvCyanHex: "#0D5F67",
        roofVerifiedHex: "#0E6D45",
        criticalRedHex: "#B3261E",
        onAccentHex: "#FCF8F0",
        textSecondaryHex: "#4D4339",
        dieBackgroundHex: "#FAF3E4",
        dieTextPrimaryHex: "#191510",
        dieTextSecondaryHex: "#4D4339",
        dieTextMutedHex: "#4D4339",
        diePanelTopHex: "#FCF8F0",
        diePanelBottomHex: "#F7F0E2",
        dieDividerHex: "#D2C5AE",
        dieTrackFillHex: "#AA987E",
        slcAmberHex: "#7A510B",
        slcBadgeTextHex: "#7A510B",
        duneCreamHex: "#FFF0C4",
        duneOchreHex: "#9A4E1C",
        duneUmberHex: "#4D2A15",
        focusRingHex: "#191510",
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

/// Dynamic Type-compatible Silica Reticle typography helpers.
public enum SilicaTypography {
    public static let displayReading = Font.system(.largeTitle, design: .default).weight(.medium).monospacedDigit()
    public static let heroReading = Font.system(size: 46, weight: .regular, design: .default).monospacedDigit()
    public static let sectionHeader = Font.system(.title2, design: .default).weight(.semibold)
    public static let cardTitle = Font.system(.headline, design: .default).weight(.semibold)
    public static let body = Font.system(.body, design: .default)
    public static let caption = Font.system(.caption, design: .default)
    public static let telemetryValue = Font.system(.title3, design: .monospaced).weight(.medium).monospacedDigit()
    public static let telemetryMono = Font.system(.subheadline, design: .monospaced).monospacedDigit()
    public static let captionMono = Font.system(.caption, design: .monospaced).monospacedDigit()
    public static let microMono = Font.system(.caption2, design: .monospaced).monospacedDigit()
}

private struct SilicaCardModifier: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme
    let cornerRadius: CGFloat

    func body(content: Content) -> some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        content
            .background(theme.surface)
            .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(theme.borderHairline, lineWidth: 1)
            )
    }
}

private struct SilicaHairlineBorderModifier: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme
    let cornerRadius: CGFloat

    func body(content: Content) -> some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        content
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(theme.borderHairline, lineWidth: 1)
            )
    }
}

private struct SilicaInstrumentWellModifier: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme
    let cornerRadius: CGFloat

    func body(content: Content) -> some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        content
            .background(theme.surfaceWell)
            .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(theme.borderHairline, lineWidth: 1)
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
