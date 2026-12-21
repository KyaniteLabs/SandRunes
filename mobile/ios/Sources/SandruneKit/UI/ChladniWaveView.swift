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
/// Interactive laboratory optical Chladni wafer plate with reticle grid, acoustic vibration, and Reduce Motion support.
public struct ChladniWaveView: View {
    private let liveMode: ChladniMode
    private let isInteractive: Bool

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorScheme) private var colorScheme
    @State private var frozenMode: ChladniMode?
    @State private var grains: [SandGrain] = []
    @State private var tick: Int = 0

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
        let buzzColor = (theme.isDark ? theme.accentCopper : theme.duneOchre).opacity(0.45)
        let quartz = (theme.isDark ? theme.sandGold : theme.accentCopper).opacity(0.88)
        let ridgeCore = theme.isDark ? theme.duneCream : theme.dieTextPrimary
        let glintColor = theme.isDark ? theme.euvCyan.opacity(0.85) : theme.euvCyan

        VStack(spacing: 0) {
            Canvas { context, size in
                let side = min(size.width, size.height)
                let rect = CGRect(x: (size.width - side) / 2, y: (size.height - side) / 2, width: side, height: side)
                context.fill(Path(rect), with: .color(theme.dieBackground))

                // Etched wafer lithography reticle grid (minor + major pitch).
                let minorStep = max(12.0, side / 12.0)
                var minorGrid = Path()
                var majorGrid = Path()
                var stepIdx = 1
                var pos = minorStep
                while pos < side {
                    let targetIsMajor = (stepIdx % 3 == 0)
                    let gx = rect.minX + pos
                    let gy = rect.minY + pos
                    if targetIsMajor {
                        majorGrid.move(to: CGPoint(x: gx, y: rect.minY))
                        majorGrid.addLine(to: CGPoint(x: gx, y: rect.maxY))
                        majorGrid.move(to: CGPoint(x: rect.minX, y: gy))
                        majorGrid.addLine(to: CGPoint(x: rect.maxX, y: gy))
                    } else {
                        minorGrid.move(to: CGPoint(x: gx, y: rect.minY))
                        minorGrid.addLine(to: CGPoint(x: gx, y: rect.maxY))
                        minorGrid.move(to: CGPoint(x: rect.minX, y: gy))
                        minorGrid.addLine(to: CGPoint(x: rect.maxX, y: gy))
                    }
                    pos += minorStep
                    stepIdx += 1
                }
                context.stroke(minorGrid, with: .color(theme.dieDivider.opacity(0.45)), lineWidth: 0.6)
                context.stroke(majorGrid, with: .color(theme.lineStrong.opacity(0.42)), lineWidth: 0.9)

                // Outer wafer frame + L-bracket EUV cyan optical corner fiducials.
                context.stroke(Path(rect), with: .color(theme.lineStrong), lineWidth: 1)
                let fid = min(10.0, side * 0.08)
                var fiducials = Path()
                fiducials.move(to: CGPoint(x: rect.minX, y: rect.minY + fid))
                fiducials.addLine(to: CGPoint(x: rect.minX, y: rect.minY))
                fiducials.addLine(to: CGPoint(x: rect.minX + fid, y: rect.minY))
                fiducials.move(to: CGPoint(x: rect.maxX - fid, y: rect.minY))
                fiducials.addLine(to: CGPoint(x: rect.maxX, y: rect.minY))
                fiducials.addLine(to: CGPoint(x: rect.maxX, y: rect.minY + fid))
                fiducials.move(to: CGPoint(x: rect.minX, y: rect.maxY - fid))
                fiducials.addLine(to: CGPoint(x: rect.minX, y: rect.maxY))
                fiducials.addLine(to: CGPoint(x: rect.minX + fid, y: rect.maxY))
                fiducials.move(to: CGPoint(x: rect.maxX - fid, y: rect.maxY))
                fiducials.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
                fiducials.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY - fid))
                context.stroke(fiducials, with: .color(theme.euvCyan), lineWidth: 1.4)

                // 3-tier optical grain rendering: buzzing antinodes, settling slopes, luminous piled nodal ridges.
                var buzzing = Path()
                var settling = Path()
                var ridges = Path()
                var glints = Path()
                let rBuzz = side * 0.0034
                let rMid = side * 0.0046
                let rCore = side * 0.0054
                let phase = reduceMotion ? ChladniFieldMath.staticPhase : Double(tick) * 0.62
                let halfSide = side * 0.48

                for (i, grain) in grains.enumerated() {
                    let e = grain.energy
                    let vib = (!paused && !reduceMotion && e > 0.14)
                        ? sin(phase + Double(i) * 0.37) * min(0.018, e * 0.012) * side
                        : 0.0
                    let x = rect.midX + CGFloat(grain.u) * halfSide
                    let y = rect.midY + CGFloat(grain.v) * halfSide + CGFloat(vib)
                    if e > 0.24 {
                        buzzing.addEllipse(in: CGRect(x: x - rBuzz, y: y - rBuzz, width: 2 * rBuzz, height: 2 * rBuzz))
                    } else if e > 0.08 {
                        settling.addEllipse(in: CGRect(x: x - rMid, y: y - rMid, width: 2 * rMid, height: 2 * rMid))
                    } else if i % 7 == 0 {
                        glints.addEllipse(in: CGRect(x: x - rCore, y: y - rCore, width: 2 * rCore, height: 2 * rCore))
                    } else {
                        ridges.addEllipse(in: CGRect(x: x - rCore, y: y - rCore, width: 2 * rCore, height: 2 * rCore))
                    }
                }
                context.fill(buzzing, with: .color(buzzColor))
                context.fill(settling, with: .color(quartz))
                context.fill(ridges, with: .color(ridgeCore))
                context.fill(glints, with: .color(glintColor))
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
            .task {
                guard grains.isEmpty else { return }
                var sample = (0..<5500).map { _ in SandGrain() }
                for _ in 0..<14 { SandGrain.step(&sample, mode: mode) }
                grains = sample
            }
            .onChange(of: mode) { newMode in
                // When static (Reduce Motion or non-interactive), settle the existing grains cleanly into the new eigenmode.
                guard (reduceMotion || !isInteractive) && !grains.isEmpty else { return }
                var next = grains
                for _ in 0..<14 { SandGrain.step(&next, mode: newMode) }
                grains = next
            }
            if isInteractive && !reduceMotion {
                Button { togglePause() } label: {
                    Text((paused ? "Resume " : "Pause ") + mode.label)
                        .foregroundColor(theme.euvCyan)
                        .frame(minWidth: 44, minHeight: 48)
                }
            } else {
                Text(mode.label).foregroundColor(theme.euvCyan).frame(minHeight: 48)
            }
        }
        .font(SilicaTypography.microMono)
        .allowsHitTesting(isInteractive && !reduceMotion)
        .task(id: "\(mode.label)-\(paused)-\(reduceMotion)-\(isInteractive)") {
            guard isInteractive && !paused && !reduceMotion else { return }
            // Finite 6.0s damped settling (150 ticks x 40ms) -> 0% idle battery drain once settled.
            for step in 0..<150 {
                guard !Task.isCancelled else { return }
                do { try await Task.sleep(nanoseconds: 40_000_000) } catch { return }
                let damp = max(0.0, 1.0 - Double(step) / 150.0)
                var next = grains
                SandGrain.step(&next, mode: mode, damping: damp)
                grains = next
                tick &+= 1
            }
        }
    }
}

private struct SandGrain {
    var u = Double.random(in: -1...1)
    var v = Double.random(in: -1...1)
    var energy = 0.5

    static func step(_ grains: inout [SandGrain], mode: ChladniMode, damping: Double = 1.0) {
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
            let kick = (0.044 * abs(z) + 0.002) * damping
            grains[i].u = reflect(u + gu*drift + Double.random(in: -1...1)*kick)
            grains[i].v = reflect(v + gv*drift + Double.random(in: -1...1)*kick)
            grains[i].energy = abs(z) * damping
        }
    }
}
#endif
