import Foundation

#if canImport(SwiftUI)
import SwiftUI
#endif

#if canImport(UIKit)
import UIKit
#endif

/// Appearance override for the Silica Reticle v4.1 mobile visual system.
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
/// Dark Obsidian-Silica and Light Alabaster-Silica palettes for Silica Reticle v4.1.
public struct SilicaHexPalette: Equatable, Sendable {
    public let backgroundHex: String
    public let surfaceHex: String
    public let surfaceWellHex: String
    public let dieBackgroundHex: String
    public let accentCopperHex: String
    public let accentBrightHex: String
    public let roofVerifiedHex: String
    public let slcAmberHex: String
    public let textPrimaryHex: String
    public let textSecondaryHex: String
    public let textMutedHex: String
    public let borderHairlineHex: String

    /// Dark Obsidian-Silica palette.
    public static let dark = SilicaHexPalette(
        backgroundHex: "#0E1013",
        surfaceHex: "#15181E",
        surfaceWellHex: "#101112",
        dieBackgroundHex: "#0E0F10",
        accentCopperHex: "#D48454",
        accentBrightHex: "#FF9956",
        roofVerifiedHex: "#39B980",
        slcAmberHex: "#E2A441",
        textPrimaryHex: "#F4F2EB",
        textSecondaryHex: "#C6C5BF",
        textMutedHex: "#AAA9A3",
        borderHairlineHex: "#2C3038"
    )

    /// Light Alabaster-Silica palette.
    public static let light = SilicaHexPalette(
        backgroundHex: "#F6F4EF",
        surfaceHex: "#FFFFFF",
        surfaceWellHex: "#E9E8E4",
        dieBackgroundHex: "#0E0F10",
        accentCopperHex: "#B25E31",
        accentBrightHex: "#D48454",
        roofVerifiedHex: "#167F53",
        slcAmberHex: "#E2A441",
        textPrimaryHex: "#201F1C",
        textSecondaryHex: "#494841",
        textMutedHex: "#635F58",
        borderHairlineHex: "#D5D2CA"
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
    public var surfaceWell: Color { Color(silicaHex: hex.surfaceWellHex) }
    public var dieBackground: Color { Color(silicaHex: hex.dieBackgroundHex) }
    public var accentCopper: Color { Color(silicaHex: hex.accentCopperHex) }
    public var accentBright: Color { Color(silicaHex: hex.accentBrightHex) }
    public var onAccent: Color { isDark ? Color(silicaHex: "#201308") : Color(silicaHex: "#FFFAF5") }
    public var roofVerified: Color { Color(silicaHex: hex.roofVerifiedHex) }
    public var slcAmber: Color { Color(silicaHex: hex.slcAmberHex) }
    public var slcBadgeText: Color { isDark ? Color(silicaHex: "#F7C978") : Color(silicaHex: "#7A4C09") }
    public var textPrimary: Color { Color(silicaHex: hex.textPrimaryHex) }
    public var textSecondary: Color { Color(silicaHex: hex.textSecondaryHex) }
    public var textMuted: Color { Color(silicaHex: hex.textMutedHex) }
    public var borderHairline: Color {
        isDark
            ? Color.white.opacity(0.13)
            : Color(silicaHex: "#2E281E", opacity: 0.15)
    }
    public var dieTextPrimary: Color { Color(silicaHex: "#FFF8EE") }
    public var dieTextSecondary: Color { Color(silicaHex: "#E7DED3") }
    public var dieTextMuted: Color { Color(silicaHex: "#BCBAB5") }
    public var dieDivider: Color { Color.white.opacity(0.14) }
    public var dieTrackFill: Color { Color.white.opacity(0.26) }
    public var diePanelTop: Color { Color(silicaHex: "#1B1B1B") }
    public var diePanelBottom: Color { Color(silicaHex: "#121314") }
    public var criticalRed: Color { isDark ? Color(silicaHex: "#E2635B") : Color(silicaHex: "#B52E28") }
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
