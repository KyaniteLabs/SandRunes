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

    public static func live(
        roofPct: Double?, thinkingActive: Bool, streamingActive: Bool, voiceListening: Bool
    ) -> ChladniMode {
        if voiceListening { return ChladniMode(m: 3, n: 7) }
        if thinkingActive { return ChladniMode(m: 3, n: 5) }
        if streamingActive { return ChladniMode(m: 4, n: 5) }
        if let pct = roofPct {
            if pct >= SiliconRoofMetrics.goalPercent { return ChladniMode(m: 4, n: 5) }
            if pct >= SiliconRoofMetrics.floorPercent { return ChladniMode(m: 3, n: 5) }
        }
        return ChladniMode(m: 2, n: 3)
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
/// Interactive Chladni standing-wave Canvas with tap-to-pause motion and Reduce Motion support.
public struct ChladniWaveView: View {
    private let liveMode: ChladniMode
    private let isInteractive: Bool

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorScheme) private var colorScheme
    @State private var frozenMode: ChladniMode?
    @State private var grains: [SandGrain] = []

    public init(mode: ChladniMode, isInteractive: Bool = true) {
        self.liveMode = mode
        self.isInteractive = isInteractive
    }

    private func togglePause() {
        frozenMode = frozenMode == nil ? liveMode : nil
    }

    public var body: some View {
        let theme = SilicaTheme(colorScheme: colorScheme)
        let mode = frozenMode ?? liveMode
        let paused = frozenMode != nil
        let quartz = theme.isDark ? theme.sandGold : theme.dieTextPrimary
        let highlight = theme.isDark ? theme.duneCream : theme.euvCyan
        VStack(spacing: 0) {
            Canvas { context, size in
                let side = min(size.width, size.height)
                let rect = CGRect(x: (size.width-side)/2, y: (size.height-side)/2, width: side, height: side)
                context.fill(Path(rect), with: .color(theme.dieBackground))
                context.stroke(Path(rect), with: .color(theme.lineStrong), lineWidth: 1)
                var sand = Path()
                var glints = Path()
                let r = side * 0.0045
                for (i, grain) in grains.enumerated() {
                    let x = rect.midX + CGFloat(grain.u)*side/2
                    let y = rect.midY + CGFloat(grain.v)*side/2
                    let dot = CGRect(x: x-r, y: y-r, width: 2*r, height: 2*r)
                    if i % 4 == 0 { glints.addEllipse(in: dot) } else { sand.addEllipse(in: dot) }
                }
                context.fill(sand, with: .color(quartz))
                context.fill(glints, with: .color(highlight))
            }
            .contentShape(Rectangle())
            .onTapGesture {
                guard isInteractive && !reduceMotion else { return }
                SilicaHaptics.selectionChanged()
                togglePause()
            }
            .accessibilityLabel("Chladni plate")
            .accessibilityValue("Mode " + mode.label + ((reduceMotion || !isInteractive) ? ", static" : (paused ? ", paused" : ", running")))
            .accessibilityHint(isInteractive && !reduceMotion ? (paused ? "Resume motion" : "Pause motion") : "")
            .task(id: mode) {
                var sample = (0..<5500).map { _ in SandGrain() }
                for _ in 0..<12 { SandGrain.step(&sample, mode: mode) }
                grains = sample
            }
            if isInteractive && !reduceMotion {
                Button { togglePause() } label: {
                    Text((paused ? "Resume " : "Pause ") + mode.label).frame(minWidth: 44, minHeight: 48)
                }
            } else {
                Text(mode.label).foregroundColor(theme.euvCyan).frame(height: 48)
            }
        }
        .font(SilicaTypography.microMono)
        .allowsHitTesting(isInteractive && !reduceMotion)
        .task(id: "\(mode.label)-\(paused)-\(reduceMotion)-\(isInteractive)") {
            guard isInteractive && !paused && !reduceMotion else { return }
            while !Task.isCancelled {
                do { try await Task.sleep(nanoseconds: 40_000_000) } catch { return }
                var next = grains
                SandGrain.step(&next, mode: mode)
                grains = next
            }
        }
    }
}

private struct SandGrain {
    var u = Double.random(in: -1...1)
    var v = Double.random(in: -1...1)

    static func step(_ grains: inout [SandGrain], mode: ChladniMode) {
        let m = Double.pi * Double(mode.m)
        let n = Double.pi * Double(mode.n)
        func reflect(_ a: Double) -> Double {
            abs(a) > 0.985 ? copysign(1.97 - abs(a), a) : a
        }
        for i in grains.indices {
            let u = grains[i].u
            let v = grains[i].v
            let z = cos(m*u)*cos(n*v) - cos(n*u)*cos(m*v)
            let gu = -m*sin(m*u)*cos(n*v) + n*sin(n*u)*cos(m*v)
            let gv = -n*cos(m*u)*sin(n*v) + m*cos(n*u)*sin(m*v)
            let drift = -0.42 * z / (gu*gu + gv*gv + 0.55)
            let kick = 0.044 * abs(z) + 0.002
            grains[i].u = reflect(u + gu*drift + Double.random(in: -1...1)*kick)
            grains[i].v = reflect(v + gv*drift + Double.random(in: -1...1)*kick)
        }
    }
}
#endif
