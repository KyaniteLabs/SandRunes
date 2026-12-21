# Design -- SandRunes (`KyaniteLabs/SandRunes`)

## Source of truth
- **Status:** approved
- **Last refreshed:** 2026-12-21
- **Primary product surfaces:** Local Web GUI (`tools/sandrune/ui_assets/index.html`, `tools/sandrune/ui_server.py`), Terminal TUI (`tools/sandrune/sandrune-tui`), Omarchy Waybar HUD (`tools/sandrune/omarchy/waybar-sandrune.css`), Android Jetpack Compose (`mobile/android/kotlin/tech/kyanitelabs/sandrune/ui/`), iOS/iPadOS SwiftUI (`mobile/ios/Sources/SandruneKit/UI/`), plus the standalone Public Product Website (`sandrunes.kyanitelabs.tech`).
- **Canonical visual & token specification:** [`DESIGN-SYSTEM.md`](DESIGN-SYSTEM.md) (v6.0 shipped 5-platform contract + Section 7 `v6.2` Pale Silica + Kyanite Photolithography spec)
- **Evidence reviewed:** Existing v4.1/v6.0 Web/TUI/Waybar/Android/iOS UI source, live `@kyanitelabs/tastecheck@2.0.1` `SHIP` (`0` FAIL / `0` WARN) audit on the standalone public site, Chrome WebGL2 + no-WebGL visual QA across dark/light/`320px`/`400%` zoom/`forced-colors`, and operator creative direction (Pale Sand Dunes, Technological Runes, Asymmetric Photolithography Silicon Dies, Volumetric Sand Cymatics, Architectural ASCII Art, and `2×4` Braille / Subpixel Art).

## Brand
- **Personality:** Tactile Silicon Instrument, Empirical & Measured, Elemental Monumentality.
- **Trust signals:** Measured hardware receipts (`99.0%` floor / `99.9%` goal LCB against independent DRAM/compute roof probes), explicit `Pending` / `SLC-assisted` honesty, zero external CDNs, zero cloud STT fallback, zero register spills.
- **Avoid:** 2024 AI-slop (purple/indigo gradients, glassmorphism, `999px` pill CTAs, emojis, stock photography), 2026 over-simplification slop (faux-Linear flat `#0a0a0a` boxes stripped of tactile craft), and fantasy rune cliches ("grimoire", "arcane", "elder futhark").

## Product goals
- **Goals:** Give engineers and daily local-LLM operators one unmistakable, high-craft hardware instrument across desktop, handheld (Steam Deck), terminal, and mobile (Android + iOS) to inspect silicon roofs, pick hardware-fit models with official sampling, run sandboxed Code Mode, dictate locally without cloud leaks, and monitor `SandRunes-Evolve`.
- **Non-goals:** Multi-user cloud SaaS workspace, Electron desktop bloat, remote telemetry or cloud speech transcription.
- **Success signals:** `@kyanitelabs/tastecheck@2.0.1 audit` EXIT 0 (`SHIP`, `0` WARN, `0` FAIL), 100% 30-token cross-platform parity, `< 150 KB` Web GUI single-file bundle, `0` horizontal overflow at `320px` / `400%` zoom, `0` `curses.error` across PTY resize storms.

## Personas and jobs
- **Primary personas:** Local-AI hardware engineers (Linux/Asahi/Steam Deck/macOS/Windows) and mobile on-device inference power users (iOS/Android).
- **User jobs:** Verify GPU/Vulkan/Metal health -> pick the best fitting 2026 model with official sampling -> run prompts/Code Mode/local voice dictation -> inspect empirical roof saturation and Evolve kernel progress.
- **Key contexts of use:** Dim engineering desktops (Obsidian Basalt Silica dark), daylight laptops/phones (Sunlit Desert Erg light), SSH/TTY sessions (TUI UTF-8 Braille & `LC_ALL=C` ASCII), Waybar top-bar glancing.

## Information architecture
- **Primary navigation:** 5-tab top reticle rail on Web (`Overview`, `Models`, `Fleet`, `Evolve`, `Code Mode`); `[1-4]` views + `[c]` Code Mode overlay + `[v]` local STT on TUI; adaptive bottom/rail tabs on Android & iOS.
- **Core routes/screens:** Overview (Hero Sand-Wafer Chladni Plate + Silicon Roof Gauge + Hardware Strip), Models (Inventory + Live Hardware Recommender + Official Sampling), Fleet (Cross-machine Receipts), Evolve (Roof Climb + Accessible History Table), Code Mode / Prompt Composer (Sandboxed Python + Local STT Mic).
- **Content hierarchy:** Live empirical silicon status -> visual Chladni resonance lock -> actionable controls.

## Design principles
- **Principle 1 (Physical Inevitability):** Quartz sand (`SiO2`) becomes silicon wafers (`Si`); acoustic Chladni waves mirror DRAM/compute roofline locking. Every ornament carries real state.
- **Principle 2 (Preserve Hardware Craft):** Tactile-recessed wells, hairline reticle streets, Bayer 8×8 dithering, and optical fiducials stay crisp; never flatten into generic flat SaaS cards.
- **Principle 3 (Honest, Offline, Fail-Closed):** Never fabricate roof certainty, never leak host paths, never fall back to cloud STT or external CDNs.

## Visual language
- **Color:** Active 5-platform local GUI contract uses `DESIGN-SYSTEM.md` Section 3 (30 semantic tokens + 6 soft alphas). The CEO-approved `v6.2` public website evolution (`DESIGN-SYSTEM.md` Section 7, queued for cross-surface port) shifts to **Kyanite Dichroic Obsidian + Pale Sunlit Silica Dunes** (`#0B0E12`, `#EADBB8`, `#DFC896`, `#4BC2D6`, `#56D6B4`, `#CBE84E`) and **Sun-Bleached Gypsum Light Mode** (`#F5F1E6`, `#09586B`) — eliminating brown/orange tones while preserving `>= 5.71:1` AA contrast and zero black boxes in Light Mode.
- **Typography:** Monospace instrument display (`JetBrains Mono` / `SF Mono` / `ui-monospace`, `tabular-nums lining-nums`) + offline geometric sans body (`IBM Plex Sans` / `Space Grotesk` / `DejaVu Sans`). Hard `12px` legibility floor.
- **Spacing/layout rhythm:** `4px/8px` wafer grid; zone-tiered density (commanding hero plate + reticle contact sheets + dense calibrated telemetry).
- **Shape/radius/elevation:** Tactile-recessed + architectural-ruled; concentric radii (`10px` outer, `6px` inner wells & controls); zero heavy drop shadows or pill CTAs.
- **Motion:** `140ms` mechanical snaps; finite `6.0s` damped Chladni settling + explicit Pause/Resume (`>= 44px`); strict zero-frame static crest under reduced motion.
- **Imagery/iconography:** `24×24` original angular Technological Runes (`R01-R08+`), `32×32` nearest-neighbor pixel-art hardware sprites + Bayer 8×8 pixel-art dune monolith, monumental ASCII banners, and `2×4` Braille / `2×2` Quadrant / `1/8th-block` subpixel art.

## Components
- **Existing components to evolve:** Chladni Wave Plate (`index.html`, `sandrune-tui`, `ChladniWaveCanvas.kt`, `ChladniWaveView.swift`), Silicon Roof Gauge (`SiliconRoofGauge.kt`, `SiliconRoofGaugeView.swift`), Live Recommend Panel, Code Mode Composer, Waybar Pill.
- **New/changed components:** Photolithography Reticle Contact Sheet (replaces generic card grids), 3D Height-Mapped Chladni Silica Plate with Pause/Resume, Bayer 8×8 Pixel-Art Empty/Boot Plate, Shared Local STT Mic Composer Control (`idle`, `requesting_permission`, `listening`, `interim`, `stopped_editable`, `cancelled_restored`, `unavailable_no_cloud`).
- **Token/component ownership:** Single source of truth in `DESIGN-SYSTEM.md`, enforced by automated 30-token cross-platform parity tests and TasteCheck `2.0.1` CI gate.

## Accessibility
- **Target standard:** WCAG 2.2 AA (`>= 4.5:1` text, `>= 3:1` UI/graphics, `>= 16:1` primary CTA focus rings).
- **Keyboard/focus behavior:** Full Tab reachability, `Escape`-then-`Tab` exit from Code Mode editor, focus preservation across async refreshes, `>= 44×44px` (Web/iOS) and `>= 48×48dp` (Android) tap targets.
- **Contrast/readability:** Verified in dark, light, `prefers-contrast: more`, and `@media (forced-colors: active)`.
- **Screen-reader semantics:** Identical VoiceOver (iOS) and TalkBack (Android) roof + thermal summaries; accessible HTML table paired with Evolve chart.
- **Reduced motion:** Immediate static resonant crest, `0` running animation frames (`prefers-reduced-motion`, `accessibilityReduceMotion`, `LaunchedEffect(reduceMotion)`).

## Responsive behavior
- **Supported breakpoints/devices:** Desktop (`1440px+`), Steam Deck (`1280×800`), narrow mobile (`390px`), extreme reflow (`320px` / `400%` zoom), terminal PTY (`60×20` to `200×60`).
- **Layout adaptations:** Reticle contact sheet collapses `4 -> 2 -> 1` columns; hero dune-wafer canvas scales fluidly with `0px` horizontal overflow; TUI adapts compact bars below 80 cols.
- **Touch/hover differences:** Non-interactive Chladni canvases disable hit-testing (`.allowsHitTesting(isInteractive)` / conditional `.clickable`); hover states never erase focus outlines.

## Interaction states
- **Loading:** Non-shifting reticle skeleton / live API spinner; never wipes user input or focused element.
- **Empty:** Bayer 8×8 pixel-art Dune-to-Silicon Monolith + single actionable CLI/picker hint.
- **Error:** High-contrast `--fault` (`#F06458` / `#B62D1C`) banner with exact actionable remediation; zero fabricated `429` or swallowed errors.
- **Success:** `--roof-ok` (`#3DD08F` / `#0E6D45`) lock badge + Chladni mode step-up `(4,5)` / `(3,7)`.
- **Disabled / Offline:** Explicit local-only notice (e.g. offline STT unavailable — zero cloud fallback).

## Content voice
- **Tone:** Direct, empirical, calm hardware-engineer prose; familiar first, payload last.
- **Terminology:** Real silicon/ML terms (`empirical DRAM roof`, `LCB`, `0 spills`, `SLC-assisted`, `local-only`). Zero marketing fluff ("quietly", "craft-first", "magic").
- **Microcopy rules:** Tabular numeric units (`t/s`, `GB/s`, `GiB`), concise actionable next steps.

## Implementation constraints
- **Framework/styling system:** Single-file zero-CDN HTML/CSS/JS (`< 150 KB`), pure-stdlib Python `curses` TUI, GTK3 Waybar CSS, Jetpack Compose, SwiftUI (`.iOS(.v16)` — zero iOS 17-only APIs).
- **Performance & verification:** `preflight_check.py`, `14/14` formal checks, `test_tui_design.py`, `test_ui_code_mode.py`, `mobile/tests/test_mobile_v41_ui.py`, and `@kyanitelabs/tastecheck@2.0.1 audit` EXIT 0 (`SHIP`) gated in `sandrune-ci.yml`.

## Approved decisions
- [x] **D1 (EUV Cyan Accent):** Approved subtle `SiO2` thin-film cyan (`#5FD3D8` / `#0D5F67`, `<= 10%` reticle accent) alongside dominant Copper/Dune Gold.
- [x] **D2 (Pixel-Art Monolith Placement):** Approved Bayer 8×8 Dune-to-Silicon Monolith in empty/boot states + README + mobile onboarding.
- [x] **D3 (Chladni Cadence):** Approved finite `6.0s` settling + explicit Pause/Resume button (WCAG 2.2.2).
- [x] **D4 (Rollout Scope):** Approved single unified 5-platform rollout (Web + Waybar + TUI + Android + iOS) + CI TasteCheck control loop as approved.
- [x] **D5 (Streaming and thinking traces)** Keep answers, trace text and timing live under reduced motion. Only the plate stays still.
- [x] **D6 (v6.2 Pale Silica + Kyanite Palette):** Approved replacing brown/orange copper-ochre tones with pale sunlit limestone-quartz sand against Obsidian Graphite and cool Kyanite Petrol/Celadon (`DESIGN-SYSTEM.md` Section 7.1).
- [x] **D7 (Photographic Asymmetric BSP Die + Volumetric Dunes):** Approved multi-zone asymmetric SRAM/BSP silicon die floorplan beneath Lipschitz-marched tall (`H=0.084`) Chladni sand dunes and rolling twilight dunes (`DESIGN-SYSTEM.md` Section 7.2).
- [x] **D8 (Standalone Site First, Cross-Surface Parity Port Second):** Ship `v6.2` first on the standalone public website (`sandrunes.kyanitelabs.tech`) while keeping `SandRunes` clean of website assets and existing v6.0 36-token tests green; port to Web GUI, TUI, Waybar, Android, and iOS in a dedicated follow-up parity PR.

## Open questions
D1 through D8 are approved.
