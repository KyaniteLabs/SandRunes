import Foundation

#if canImport(SwiftUI)
import SwiftUI
#endif

/// Harmonic eigenmode `(m, n)` for the Chladni standing-wave indicator.
public struct ChladniMode: Equatable, Hashable, Sendable {
    public let m: Int
    public let n: Int

    public init(m: Int, n: Int) {
        self.m = m
        self.n = n
    }

    public var label: String {
        "(\(m),\(n))"
    }

    /// Four canonical modes shared with Android and Desktop/TUI v4.1 specs.
    public static let canonicalModes: [ChladniMode] = [
        ChladniMode(m: 2, n: 3),
        ChladniMode(m: 3, n: 5),
        ChladniMode(m: 4, n: 5),
        ChladniMode(m: 3, n: 7)
    ]

    public static func mode(at index: Int) -> ChladniMode {
        let count = canonicalModes.count
        let safeIndex = ((index % count) + count) % count
        return canonicalModes[safeIndex]
    }
}

/// Pure mathematical Chladni nodal field evaluator (testable without UI rendering).
public enum ChladniFieldMath {
    /// Fixed phase used when Reduce Motion is enabled.
    public static let staticPhase: Double = 0.65

    /// Evaluates the standing-wave Chladni amplitude at normalized coordinates `nx, ny` in `[-1, 1]`.
    public static func amplitude(
        nx: Double,
        ny: Double,
        mode: ChladniMode,
        phase: Double
    ) -> Double {
        let m = Double(mode.m)
        let n = Double(mode.n)
        let termA = cos(m * .pi * nx * 0.5 + phase * 0.18) * cos(n * .pi * ny * 0.5)
        let termB = cos(n * .pi * nx * 0.5 - phase * 0.14) * cos(m * .pi * ny * 0.5)
        return abs(termA - termB)
    }

    /// Evaluates the traveling harmonic carrier ribbon y-offset in `[-1, 1]` at normalized `nx`.
    public static func carrierOffset(
        nx: Double,
        mode: ChladniMode,
        phase: Double
    ) -> Double {
        let env = 0.52 + 0.48 * cos(nx * 1.35)
        let primary = sin(nx * .pi * Double(mode.m) + phase) * 0.32
        let harmonic = cos(nx * .pi * (Double(mode.n) * 0.5) - phase * 0.7) * 0.18
        return (primary + harmonic) * env
    }

    /// Computes nodal tolerance band tightened as roof utilization approaches 100%.
    public static func nodalTolerance(roofPercent: Double?) -> Double {
        let pct = roofPercent ?? 98.6
        let lock = max(0.0, min(1.0, (pct - 90.0) / 10.0))
        return 0.22 - lock * 0.05
    }
}

#if canImport(SwiftUI)
/// Interactive Chladni standing-wave Canvas with tap-to-cycle modes and Reduce Motion support.
public struct ChladniWaveView: View {
    @Binding private var modeIndex: Int
    private let roofPercent: Double?
    private let isInteractive: Bool

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var startDate: Date = Date()

    public init(
        modeIndex: Binding<Int>,
        roofPercent: Double? = nil,
        isInteractive: Bool = true
    ) {
        self._modeIndex = modeIndex
        self.roofPercent = roofPercent
        self.isInteractive = isInteractive
    }

    private var activeMode: ChladniMode {
        ChladniMode.mode(at: modeIndex)
    }

    public var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0, paused: reduceMotion)) { timeline in
            let elapsed = timeline.date.timeIntervalSince(startDate)
            let phase = reduceMotion ? ChladniFieldMath.staticPhase : (elapsed * 1.1)

            ZStack(alignment: .bottomTrailing) {
                Canvas(opaque: true, colorMode: .linear, rendersAsynchronously: true) { context, size in
                    drawField(in: context, size: size, phase: phase)
                }

                if isInteractive {
                    modeBadge
                        .padding(10)
                }
            }
        }
        .contentShape(Rectangle())
        .onTapGesture {
            guard isInteractive else { return }
            modeIndex = (modeIndex + 1) % ChladniMode.canonicalModes.count
            SilicaHaptics.selectionChanged()
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Standing wave indicator")
        .accessibilityValue("Mode \(activeMode.label)")
        .accessibilityHint(isInteractive ? "Double tap to cycle standing wave mode" : "")
        .accessibilityAddTraits(isInteractive ? .isButton : .isImage)
    }

    private var modeBadge: some View {
        HStack(spacing: 5) {
            Image(systemName: "waveform")
                .font(.system(size: 11, weight: .semibold))
            Text(activeMode.label)
                .font(SilicaTypography.microMono)
        }
        .foregroundColor(Color(silicaHex: "#FFD6A8"))
        .padding(.horizontal, 9)
        .padding(.vertical, 5)
        .background(Color(silicaHex: "#18120D", opacity: 0.72))
        .clipShape(Capsule())
        .overlay(
            Capsule()
                .strokeBorder(Color(silicaHex: "#FBD8A4", opacity: 0.30), lineWidth: 1)
        )
    }

    private func drawField(in context: GraphicsContext, size: CGSize, phase: Double) {
        let width = max(1.0, size.width)
        let height = max(1.0, size.height)
        let rect = CGRect(origin: .zero, size: size)

        // Obsidian silicon substrate background.
        context.fill(Path(rect), with: .color(Color(silicaHex: "#0E0F10")))

        // Subtle warm copper die glow on the right hemisphere so left text stays legible.
        let center = CGPoint(x: width * 0.72, y: height * 0.48)
        let glowRadius = max(width * 0.48, height * 0.85)
        let glowGradient = Gradient(colors: [
            Color(silicaHex: "#D48454", opacity: 0.24),
            Color(silicaHex: "#7A3D1B", opacity: 0.10),
            Color(silicaHex: "#0E0F10", opacity: 0.0)
        ])
        context.fill(
            Path(rect),
            with: .radialGradient(
                glowGradient,
                center: center,
                startRadius: 2,
                endRadius: glowRadius
            )
        )

        // Perspective silicon die framing lines on the right side.
        drawSiliconGrid(in: context, width: width, height: height)

        // Chladni standing-wave dot-matrix + harmonic carrier ribbon.
        let mode = activeMode
        let tol = ChladniFieldMath.nodalTolerance(roofPercent: roofPercent)
        let cols = max(24, min(58, Int(width / 7.0)))
        let rows = max(14, min(28, Int(height / 7.0)))
        let stepX = width / Double(cols)
        let stepY = height / Double(rows)

        for col in 0..<cols {
            let nx = (Double(col) / Double(max(1, cols - 1))) * 2.0 - 1.0
            let carrier = ChladniFieldMath.carrierOffset(nx: nx, mode: mode, phase: phase)
            let ribbonRow = Double(rows) * 0.5 + carrier * Double(rows) * 0.34
            let xPos = (Double(col) + 0.5) * stepX
            // Keep left reading area quiet with a smooth horizontal readability taper.
            let horizontalMask = max(0.18, min(1.0, (xPos / width - 0.16) / 0.34))

            for row in 0..<rows {
                let ny = (Double(row) / Double(max(1, rows - 1))) * 2.0 - 1.0
                let yPos = (Double(row) + 0.5) * stepY
                let amp = ChladniFieldMath.amplitude(nx: nx, ny: ny, mode: mode, phase: phase)
                let ribDist = abs(Double(row) - ribbonRow)

                if ribDist < 0.72 {
                    let dotRect = CGRect(x: xPos - 1.35, y: yPos - 1.35, width: 2.7, height: 2.7)
                    context.fill(
                        Path(ellipseIn: dotRect),
                        with: .color(Color(silicaHex: "#FFCB8B", opacity: 0.90 * horizontalMask))
                    )
                } else if amp < tol {
                    let lum = 1.0 - (amp / tol)
                    let radius = lum > 0.62 ? 1.2 : 0.95
                    let alpha = (lum > 0.62 ? 0.84 : (0.24 + lum * 0.46)) * horizontalMask
                    let dotColor = lum > 0.62
                        ? Color(silicaHex: "#F09A4A", opacity: alpha)
                        : Color(silicaHex: "#BA682C", opacity: alpha)
                    let dotRect = CGRect(
                        x: xPos - radius,
                        y: yPos - radius,
                        width: radius * 2.0,
                        height: radius * 2.0
                    )
                    context.fill(Path(ellipseIn: dotRect), with: .color(dotColor))
                } else if (col % 4 == 0) && (row % 4 == 0) {
                    let dotRect = CGRect(x: xPos - 0.65, y: yPos - 0.65, width: 1.3, height: 1.3)
                    context.fill(
                        Path(ellipseIn: dotRect),
                        with: .color(Color(silicaHex: "#9B8C7C", opacity: 0.14 * horizontalMask))
                    )
                }
            }
        }

        // Left-side legibility gradient scrim matching v4.1 instrument face.
        let scrim = Gradient(stops: [
            .init(color: Color(silicaHex: "#0E0F10", opacity: 0.96), location: 0.0),
            .init(color: Color(silicaHex: "#0E0F10", opacity: 0.88), location: 0.34),
            .init(color: Color(silicaHex: "#0E0F10", opacity: 0.0), location: 0.62),
            .init(color: Color(silicaHex: "#0E0F10", opacity: 0.14), location: 1.0)
        ])
        context.fill(
            Path(rect),
            with: .linearGradient(
                scrim,
                startPoint: CGPoint(x: 0, y: height * 0.5),
                endPoint: CGPoint(x: width, y: height * 0.5)
            )
        )
    }

    private func drawSiliconGrid(in context: GraphicsContext, width: Double, height: Double) {
        let cx = width * 0.74
        let cy = height * 0.50
        let halfW = min(width * 0.24, height * 0.62)
        let halfH = halfW * 0.54

        var outline = Path()
        outline.move(to: CGPoint(x: cx, y: cy - halfH))
        outline.addLine(to: CGPoint(x: cx + halfW, y: cy))
        outline.addLine(to: CGPoint(x: cx, y: cy + halfH))
        outline.addLine(to: CGPoint(x: cx - halfW, y: cy))
        outline.closeSubpath()

        context.stroke(
            outline,
            with: .color(Color(silicaHex: "#D48454", opacity: 0.28)),
            lineWidth: 0.9
        )

        var inner = Path()
        let scale = 0.84
        inner.move(to: CGPoint(x: cx, y: cy - halfH * scale))
        inner.addLine(to: CGPoint(x: cx + halfW * scale, y: cy))
        inner.addLine(to: CGPoint(x: cx, y: cy + halfH * scale))
        inner.addLine(to: CGPoint(x: cx - halfW * scale, y: cy))
        inner.closeSubpath()

        context.stroke(
            inner,
            with: .color(Color(silicaHex: "#FFD49B", opacity: 0.14)),
            lineWidth: 0.6
        )
    }
}
#endif
