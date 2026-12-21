# Design System -- SANDRUNES v6.0 ("Sand-to-Silicon Lithographic Cymatics")

**Status:** approved
**Version:** 6.0 (S+++ Six-Pillar Architecture)
**Date:** 2026-12-17
**Governance:** `DESIGN.md` + `@kyanitelabs/tastecheck@2.0.1` (`design-system-interview` + `audit` EXIT 0 `SHIP`) + UI review (Two-Era Rubric v2) + regression checks
**Surfaces covered (1:1 unified contract, INCLUDING iOS):**
1. **Web GUI** (`tools/sandrune/ui_assets/index.html`, `tools/sandrune/ui_server.py`)
2. **Terminal TUI** (`tools/sandrune/sandrune-tui`)
3. **Omarchy Waybar HUD** (`tools/sandrune/omarchy/waybar-sandrune.css`, `tools/sandrune/sandrune`)
4. **Android Native GUI** (`mobile/android/kotlin/tech/kyanitelabs/sandrune/ui/`)
5. **iOS / iPadOS Native GUI** (`mobile/ios/Sources/SandruneKit/UI/`, iOS 16+)
6. **Public Product Website** (`sandrunes.kyanitelabs.tech`, maintained in a separate website repository — implements `v6.2` Pale Silica + Kyanite Photolithography evolution in Section 7, queued for cross-surface port)

---

## 1. The Thesis: Six References Unified Into One Inevitable Physical Reality

> **North star (one line):** *Sand-to-Silicon Lithographic Cymatics* -- wind-sculpted barchan desert dunes physically metamorphosing into close-up EUV photolithography silicon dies, carved with an original 45°/90° technological rune lexicon, animated by 3D height-mapped Chladni silica sand standing waves, and expressed identically across GUI and CLI via crafted Bayer 8×8 pixel art, monumental ASCII schematics, and 2×4 Braille / 2×2 Quadrant / 1/8th-block subpixel art.

**Why every single reference is physically load-bearing (not skin-deep theming):**
1. **SAND DUNES (`SiO2` raw mineral):** Quartz sand IS unrefined silicon. Wind-carved barchan slip-faces, warm backlit dune crests (`#FFF0C4 -> #F2CB78 -> #E38B48 -> #4D2A15`), and desert-erg topography anchor both the dark bedrock horizon and the **Sunlit Desert Erg** light theme (`#F3ECDF`).
2. **TECHNOLOGICAL RUNES:** Zero fantasy cliches ("elder futhark", "grimoire"). An original **24×24 silicon-trace glyph alphabet** (`R01-R08+`) built strictly from 45°/90° chamfered Manhattan photolithography traces and bond-pad vias -- giving every hardware family (`AGX 0x6F`, `RDNA2`, `TURING`, `ANV`, `METAL`, `UEFI`), engine pass (`EVOLVE GF(2)`, `PRO-KV`, `ROOF 99.9%`), and local control (`CODE SECCOMP`, `VOICE LOCAL`) an unmistakable carved die sigil.
3. **CHIP PHOTOLITHOGRAPHY (Macro EUV/DUV Wafer Reticle):** Real multi-layer silicon reticle architecture: subtle SRAM cell substrate etch, M1-M4 Manhattan copper + EUV cyan interconnect buses with 45° elbows and via pads, perimeter copper wirebond arrays, optical Vernier alignment crosshairs (`⊕`), wafer-lot stamps (`LOT SR-V6 · RETICLE 0x6F`), and thin-film `SiO2` interference diffraction rim sheen (`#E38B48 -> #FFF0C4 -> #5FD3D8`). Never flattened into generic 1px SaaS cards (UI review Craftsmanship Preservation Check!).
4. **SAND CYMATICS (Physical 3D Height-Mapped Chladni Silica Plate):** Not sparse flat dots -- real directional desert-sunlit height-field accumulation `H(x,y) = exp(-(|Z(x,y)|/sigma)^2)` where piled quartz ridges catch warm sunlit gold on the windward face and cast crisp umber micro-shadows into dark monocrystalline silicon troughs. Harmonic mode `(m,n)` encodes real hardware truth: `(2,3)` Standby -> `(3,5)` Active Decode / Local Voice STT RMS -> `(4,5)` Roof Floor `>= 99.0%` LCB -> `(3,7)` Roof Goal `>= 99.9%` / `0x6f` Peak.
5. **ASCII ART:** Museum-grade, column-exact monumental CLI/TUI/README wafer-schematic banners (`SANDRUNES` etched block wordmark + 3-column subpixel inspection strip + `LC_ALL=C` pure-ASCII fallback).
6. **PIXEL ART & SUBPIXEL ART:** True nearest-neighbor (`1×/2×` integer scale) **Bayer 8×8 ordered-dithered pixel-art desert-to-silicon scenes** (barchan dunes parting to reveal glowing EUV silicon traces beneath a monolithic rune die) + **32×32 hardware die sprites** (`AGX 0x6F`, `CHLADNI`, `SR RUNE`), unified with **2×4 Unicode Braille (`⠀..⣿`)**, **2×2 Quadrant (`▖▗▘▝▚▞▙▛▜▟`)**, and **1/8th-block (`▏▎▍▌▋▊▉█`)** subpixel telemetry!

---

## 2. TasteCheck 2.0.1 Design System Interview (All 10 Canonical Dimensions)

| ID | Group | Commitment | Evidence & Product Consequence | Rejected Alternative | Confirmation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `reference` | orientation | **All 6 operator references fused:** Sand Dunes + Technological Runes + Macro Chip Photolithography + Height-Mapped Sand Cymatics + Monumental ASCII Art + Bayer 8×8 Pixel/Subpixel Art. | Directly honors every single reference named by Simon; visually impossible to mistake for any other AI tool. | Timid dark dashboard with a tiny wave thumbnail or generic fantasy runes. | confirmed |
| `personality` | orientation | **Tactile Silicon Instrument** · **Empirical & Measured** · **Elemental Monumentality**. | SandRunes proves hardware roofs (`99.0-99.9%` LCB) with formal Z3/SPIR-V receipts; the UI must feel like an ASML wafer microscope set in the desert. | Plush consumer chat bubbles, faux-Linear flat gray boxes, or neon cyberpunk slop. | confirmed |
| `aesthetic` | aesthetic | **Sand-to-Silicon Lithographic Cymatics** -- tactile-recessed obsidian basalt wafer wells (`#090807`), sunlit barchan dune strata, thin-film `SiO2` diffraction edges (`#E38B48 -> #5FD3D8`), and carved reticle contact sheets. | Passes UI review Two-Era Rubric v2 (defeats both 2024 purple-gradient slop AND 2026 over-simplification flat-card slop). | Flat 1px `#0a0a0a` bento cards. | confirmed |
| `type` | aesthetic | **Zero-CDN Instrument Monospace Display + Geometric Humanist Body:** Display/Headings/Telemetry/Code/ASCII/Braille: `"JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace` (`tabular-nums lining-nums`); Body prose: `"IBM Plex Sans", "Space Grotesk", "DejaVu Sans", sans-serif` (offline local fallback, never generic bare `system-ui` headline tell). | Passes TasteCheck `resources` (zero external font CDN) AND `templateSlop` (no generic `system-ui` display tell); rock-steady live `t/s` and `GB/s` tables. | External Google Fonts or bare `system-ui` display headings. | confirmed |
| `color_mode` | aesthetic | **Full Dual-Theme Parity (ZERO Black Boxes in Light Mode, ZERO Cold Navy in Dark Mode):** `:root[data-theme="dark"]` **Obsidian Basalt Silica** (`#0D0B09`, OKLCH H=68 deg warm volcanic basalt matching Light Mode's desert mineral hue, glowing golden quartz on `#090807` obsidian silicon) + `:root[data-theme="light"]` **Full Sunlit Desert Erg** (`#F3ECDF` / ceramic `#FAF3E4` Chladni plate with **dark iron-oxide magnetite & roasted-copper sand**, desert-paper TUI `#FAF5EA`, daylight Bayer 8×8 sandstone monolith, blueprint ceramic `32×32` sprites — **explicit ban on giant black squares in Light Mode**) + `prefers-color-scheme` + `@media (forced-colors: active)` + `prefers-contrast: more`. **30 Canonical Tokens + 6 Soft Alphas**. | Measured `>= 4.51:1` AA on every interactive/accent token across all surfaces including `--well` (`>= 5.59:1` dark, `>= 5.15:1` light on `--bg`/`--surface`) and `>= 13.4:1` AAA on primary text & offset focus rings (`15.38-17.17:1` dark, `13.47-15.46:1` light) in BOTH themes. | Dark-only theme, cold blue-slate dark backgrounds, black wells pasted inside light mode, or low-contrast (`1.39:1`) focus rings. | confirmed |
| `density_shape` | composition | **Zone-tiered tactile density** -- commanding full-bleed Hero Sand-Wafer Plate; hairline-ruled reticle contact sheets (`1px` internal mask streets instead of disconnected floating cards); dense calibrated tables & Code Mode well. **Concentric radii:** outer `10px`, inner wells `6px` (`r_inner = max(0, r_outer - pad)`), standalone controls `6px`, `>= 44×44px` Web/iOS & `>= 48×48dp` Android tap targets. | Eliminates TasteCheck `templateSlop` ("uniform 3-card grid") and `tapTargets` failures while preserving rich hardware bevels/recesses. | Generic 3-card grids or `999px` pill CTAs. | confirmed |
| `structure_rhythm` | composition | **Photolithography Wafer-Die Reticle Grid (`4px/8px` scale):** Etched Reticle Topbar (Brand S-Rune + Live API + Theme toggle) -> Tab Rail (`Overview`, `Models`, `Fleet`, `Evolve`, `Code Mode`) -> Full-Bleed Dunes × EUV Wafer × Height-Mapped Chladni Hero -> Reticle Telemetry Strip -> Single-focus Workspace. Zero horizontal overflow at `320px` and `400%` zoom. | Clear hardware-first reading hierarchy on desktop (1440px), Steam Deck (1280×800), and mobile (390px/320px). | Multi-sidebar IDE bloat or centered marketing hero. | confirmed |
| `signature` | distinctiveness | **Real 9,000-Grain Stochastic Chladni Sand-on-Wafer Plate fused with Barchan Dunes & EUV Traces** (Web `<canvas>` + Android `Canvas` + iOS `SwiftUI Canvas`) + **Column-Exact 2×4 Braille / 2×2 Quadrant / 1/8th-Block Subpixel Art** (TUI & Web micro-telemetry). **ZERO cosmetic mode buttons:** harmonic mode `(m,n)` is driven strictly by real live telemetry (`(2,3)` idle, `(3,5)` streaming decode, `(4,5)` thinking trace / roof floor `>=99%`, `(3,7)` `0x6f` peak / roof goal `>=99.9%`, live mic RMS during STT) — every UI button MUST perform a real operational action. | Unmistakable living signature across all 5 surfaces that visually encodes empirical roof attainment, live inference/thinking state, and local voice RMS without fake aesthetic controls. | Decorative disconnected SVG backgrounds or cosmetic `(3,5)/(4,5)/(3,7)` mode buttons. | confirmed |
| `imagery_iconography` | distinctiveness | **Zero stock photos, zero emojis, zero external packs.** Three harmonized visual craft tiers: (1) `24×24` angular silicon-trace Technological Runes (`R01-R08+`), (2) `32×32` nearest-neighbor pixel-art hardware sprites + Bayer 8×8 pixel-art dune-to-silicon horizon, (3) `2×4` Braille + `2×2` Quadrant + `1/8th-block` + monumental ASCII art. | Every single art form Simon requested has an explicit, governed home and degrades cleanly to `LC_ALL=C` ASCII + `NO_COLOR=1`. | Stock icons or mismatched illustration styles. | confirmed |
| `motion` | motion | **WCAG 2.2.2 Safe Damped Acoustic Physics:** `140ms` crisp mechanical snaps on controls; Chladni sand settles along a **finite `6.0s` damped acoustic trajectory** onto resonant nodal crests and rests calm until hardware mode/telemetry changes or local voice STT is active, **plus explicit Pause/Resume toggle (`>= 44×44px`)**. Strict `prefers-reduced-motion: reduce` / `accessibilityReduceMotion` / `systemReduceMotion()` = **0 running frames** (immediate high-contrast static crest). | Satisfies WCAG 2.2.2 (Pause/Stop/Hide) + battery discipline on mobile/laptops + vestibular safety. | Infinite unpauseable 60fps loops. | confirmed |

---

## 3. Canonical Token Block (30 Semantic Tokens + 6 Soft Alphas — 1:1 Across All 5 Platforms)

The 30 tokens comprise 24 colors, three radii and three font stacks. Six translucent colors support borders, shadows and state backgrounds.

```css
:root,
:root[data-theme="dark"] {
  --bg: #0D0B09;
  --surface: #14110E;
  --surface-hi: #1D1814;
  --well: #090807;
  --die-bg: #090807;
  --die-ink: #F5EFE4;
  --die-ink-muted: #B2A695;
  --die-line: #2E2720;
  --die-track: #50463D;
  --ink: #F5EFE4;
  --ink-muted: #B2A695;
  --line: #2E2720;
  --line-hi: #50463D;
  --copper: #E38B48;
  --copper-hot: #FFB770;
  --copper-soft: rgba(227, 139, 72, 0.16);
  --dune-gold: #F2CB78;
  --dune-cream: #FFF0C4;
  --dune-ochre: #B8672B;
  --dune-umber: #4D2A15;
  --euv-cyan: #5FD3D8;
  --euv-cyan-soft: rgba(95, 211, 216, 0.14);
  --roof-ok: #3DD08F;
  --roof-ok-soft: rgba(61, 208, 143, 0.16);
  --fault: #F06458;
  --fault-soft: rgba(240, 100, 88, 0.16);
  --on-copper: #0D0B09;
  --focus-ring: #F5EFE4;
  --surface-rim: rgba(242, 203, 120, 0.16);
  --shade: rgba(0, 0, 0, 0.4);
  --r-outer: 10px;
  --r-control: 6px;
  --r-inner: 6px;
  --font-display: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace;
  --font-sans: "IBM Plex Sans", "Space Grotesk", "DejaVu Sans", sans-serif;
  --font-mono: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace;
}

:root[data-theme="light"] {
  --bg: #F3ECDF;
  --surface: #FBF7EF;
  --surface-hi: #EFE7D8;
  --well: #E7DEC9;
  --die-bg: #FAF3E4;
  --die-ink: #191612;
  --die-ink-muted: #4E453B;
  --die-line: #CFC4B0;
  --die-track: #A99B84;
  --ink: #191612;
  --ink-muted: #4E453B;
  --line: #CFC4B0;
  --line-hi: #A99B84;
  --copper: #9A4617;
  --copper-hot: #7D360E;
  --copper-soft: rgba(154, 70, 23, 0.12);
  --dune-gold: #7A510B;
  --dune-cream: #FFF0C4;
  --dune-ochre: #9A4E1C;
  --dune-umber: #4D2A15;
  --euv-cyan: #0D5F67;
  --euv-cyan-soft: rgba(13, 95, 103, 0.12);
  --roof-ok: #0E6D45;
  --roof-ok-soft: rgba(14, 109, 69, 0.12);
  --fault: #B62D1C;
  --fault-soft: rgba(182, 45, 28, 0.12);
  --on-copper: #FBF7EF;
  --focus-ring: #191612;
  --surface-rim: rgba(255, 255, 255, 0.88);
  --shade: rgba(54, 35, 5, 0.11);
  --r-outer: 10px;
  --r-control: 6px;
  --r-inner: 6px;
  --font-display: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace;
  --font-sans: "IBM Plex Sans", "Space Grotesk", "DejaVu Sans", sans-serif;
  --font-mono: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace;
}
```

---

## 4. Cross-Platform Architecture & Accessibility Guarantees (All 5 Platforms INCLUDING iOS)

- **Web GUI (`index.html`, `ui_server.py`):** Full-bleed Hero Sand-Dune × EUV Wafer × 3D Height-Mapped Chladni Canvas + Pause/Resume control (`>= 44px`), Reticle Contact Sheet for Runes & Fleet, Bayer 8×8 Pixel-Art empty/boot states, 2×4 Braille telemetry micro-bar, Code Mode editor with `Escape`-then-`Tab` keyboard escape, Evolve chart paired with accessible tabular history, preserved focus across async refreshes, shared Local STT mic composer (zero cloud/storage/logs), `>= 16:1` offset focus rings, `@media (forced-colors: active)`, `< 150 KB` zero-CDN single-file bundle.
- **Terminal TUI (`sandrune-tui`):** Monumental `SANDRUNES` ASCII header + 2×4 Braille Chladni field + 2×2 Quadrant dune ridge + 1/8th-block VRAM/Roof bars + `[p]` pause key in footer bar + `[c]` Code Mode overlay + `[v]` local STT trigger + `LC_ALL=C` pure-ASCII & `NO_COLOR=1` zero-ANSI fallback + `TERM=""` safe fallback to `--once`.
- **Omarchy Waybar (`waybar-sandrune.css`):** Etched copper/cyan reticle wafer pill (`◈` active / `⊕` `0x6f` / `▲` warn) + high-contrast GTK3 states.
- **Android Jetpack Compose (`mobile/android/.../ui/`) & iOS SwiftUI (`mobile/ios/Sources/SandruneKit/UI/`):** Strict 1:1 30-token + 6-alpha parity (`SilicaTheme.kt` & `SilicaTheme.swift` with **Full Sunlit Desert Light Mode — ZERO black boxes**: sunlit travertine ceramic Chladni plate `#FAF3E4` with dark magnetite/copper sand in Light Mode, obsidian plate with golden quartz in Dark Mode), radial Silicon Roof arc gauge + bus traces + live Chladni hero, segmented Jetsam/UMA memory bar + Braille throughput sparkline, live streaming collapsible `<thinking>` trace drawer + streaming answer + inline Code Mode receipt, shared local on-device Speech-to-Text mic composer, 5-rune bottom wafer dock, `LaunchedEffect(reduceMotion)` on Android, `.allowsHitTesting(isInteractive)` on iOS, zero iOS 17-only APIs, identical VoiceOver/TalkBack accessibility summaries including thermal state, `>= 48dp` / `>= 44pt` touch targets.

---

## 5. Design Control Loop (approved regression checks)

To keep all 5 surfaces locked at **S+++** as engineers and agents ship future PRs:
- **Set point:** `0` TasteCheck `2.0.1` FAILs, `0` WARNs, `100%` 30-token cross-platform parity (Web/Waybar/TUI/Android/iOS), `100%` `test_tui_design.py` + `test_ui_code_mode.py` + `mobile/tests` pass in CI.
- **Sensor (local + CI):** `npx -y @kyanitelabs/tastecheck@2.0.1 audit` (Chromium CDP) + `python3 -m unittest` (`test_tui_design.py`, `test_ui_code_mode.py`, `mobile/tests/test_mobile_v41_ui.py`) + `preflight_check.py`.
- **Controller:** Prioritizes any drift in strict UI review order (`P0` a11y/contrast/leaks -> `P1` craft/cymatics/rune/pixel-art regression -> `P2` token/radius drift -> `P3` micro-polish), scoped to one reviewable PR per surface.
- **Actuator:** Scoped coding agent executing against `DESIGN.md` + `DESIGN-SYSTEM.md` + Visual-Ralph screenshot diff verification.
- **Dampener:** CI hard gate blocking merge on any TasteCheck `HOLD`, token parity mismatch, or missing unit test execution (`sandrune-ci.yml`).

---

## 6. Approved decisions (D1-D5)

| # | Decision | Approved choice | Alternative |
| :--- | :--- | :--- | :--- |
| **D1** | **EUV Cyan Diffraction Accent (`#5FD3D8` / `#0D5F67`)** | Keep as a subtle, authentic `SiO2` thin-film photolithography reticle/alignment accent (`<= 10%` area) pairing with dominant Copper/Dune Gold (`>= 90%`). | Pure monochrome Copper + Sand Gold only (no EUV cyan highlight). |
| **D2** | **Pixel-Art Dune Monolith (`180×76 @ 2×`) placement** | Use as the iconic header/empty-state artwork in Web GUI (`Models`/`Evolve` empty states & About/Boot drawer), README hero option, and Android/iOS onboarding. | Keep pixel-art exclusively in the Evolve/About drawers and ASCII/Braille in TUI. |
| **D3** | **Chladni Animation Cadence (WCAG 2.2.2)** | Finite `6.0s` physical sand settling onto nodal crests + Pause/Resume button (`>= 44px`), re-excited on mode/telemetry change or live Voice STT RMS. | Continuous live loop with always-visible Pause/Resume button. |
| **D4** | **Implementation Rollout Scope** | Ship all 5 platforms together (Web GUI + Waybar + TUI + Android Compose + iOS SwiftUI) + CI TasteCheck dampener on each pull request. | Ship Web/Waybar/TUI first, Android/iOS second. |
| **D5** | **Streaming & Thinking Traces** | Live token-by-token streaming of BOTH collapsible `<thinking>` trace drawers (EUV cyan/verdigris rail, live tok + elapsed timer, strictly isolated from Code Mode execution) AND final answer tokens across Web GUI, TUI, Android, iOS, and Waybar phase pill (`aria-live="polite"`, live text with a static plate under reduced motion). | Show thinking traces collapsed by default until clicked. |
| **D6** | **v6.2 Pale Silica + Kyanite Palette (Zero Brown/Orange)** | Replace copper/ochre/umber brown-orange tones (`#E38B48`, `#B8672B`, `#4D2A15`) with pale sunlit limestone-quartz sand (`#EADBB8`, `#DFC896`) against Obsidian Graphite (`#0B0E12`), Petrol-Cerulean (`#4BC2D6`), Celadon (`#56D6B4`), and Chartreuse (`#CBE84E`), with Sun-Bleached Silica Gypsum (`#F5F1E6`) + Prussian Kyanite (`#09586B`) in Light Mode. | Keep warm copper/ochre orange palette or over-correct into cold flat gray. |
| **D7** | **Asymmetric BSP Photolithography Die + Volumetric Dunes** | Render a photographic asymmetric silicon die floorplan (dense vertical SRAM banks, central metallic bus spine, 4-level recursive BSP logic blocks, diffraction sheen) beneath tall (`H=0.084`) Lipschitz-marched 34° slip-face Chladni dunes with aeolian wind ripples and rolling twilight dunes around the wafer. | Uniform checkerboard grid or low-relief flat Chladni ripples. |
| **D8** | **Two-Stage Cross-Surface Rollout** | Ship `v6.2` first on the standalone public website (`sandrunes.kyanitelabs.tech`) while keeping Section 3's v6.0 36-token contract green for existing `test_web_theme_contract` tests in `SandRunes`; port `v6.2` across Web GUI, TUI, Waybar, Android, and iOS in a dedicated parity PR. | Keep website assets inside the `llama.cpp` fork or break existing 36-token CI tests mid-flight before porting mobile/desktop surfaces. |

---

## 7. Public Product Website (`sandrunes.kyanitelabs.tech`) & `v6.2` Visual Evolution (Approved 2026-12-21)

The public website (maintained in a separate website repository: `index.html`, `styles.css`, `app.js`, `benchmarks.json`, `install.sh`, `install.ps1`, `llms.txt`) introduces the CEO-approved **`v6.2` Pale Silica Dunes & Kyanite Photolithography** direction. Section 3 above remains the active parity contract for the shipped v6.0 local Web GUI / TUI / Waybar / Android / iOS clients until ported together in a follow-up parity PR (Decision **D8**).

### 7.1 `v6.2` Palette Tokens (`styles.css`)

| Role | Dark: Obsidian + Pale Silica Dunes | Light: Sun-Bleached Gypsum + Prussian Kyanite | Contrast / Rule |
| :--- | :--- | :--- | :--- |
| Canvas / Surface / Well | `#0B0E12` / `#11161D` / `#070A0D` | `#F5F1E6` / `#FAF8F1` / `#EAE4D4` | Zero black boxes in Light Mode; responds live to `prefers-color-scheme` and manual `[data-theme]` toggle |
| Hairlines (`--line` / `--line-hi`) | `#212C38` / `#344659` | `#CFC6B2` / `#9C927E` | Architectural hairline rules (zero SaaS glow cards) |
| Ink (`--ink` / `--ink-dim` / `--ink-faint`) | `#F4EFE2` / `#AAB6C2` / `#8E9CA9` | `#12171D` / `#3C4752` / `#4A5560` | Verified `>= 5.71:1` AA across all `1,025` light pairs and `>= 6.46:1` dark pairs |
| Silica Sand (`--quartz` / `--sand`) | `#EADBB8` / `#DFC896` | `#26323D` / `#09586B` | Pale sunlit limestone-quartz in Dark; cool mineral ink in Light (zero brown/orange) |
| Kyanite Accents (`--petrol` / `--celadon` / `--chartreuse`) | `#4BC2D6` / `#56D6B4` / `#CBE84E` | `#09586B` / `#08634B` / `#425900` | Cool petrol/verdigris shadows & diffraction highlights; `forced-colors: active` maps `.skip-link` and `.cta-primary` to `Canvas`/`LinkText` |

### 7.2 3D Hero Shader, Fallback & Interactive Guarantees (`app.js`)

- **Photographic EUV Silicon Die Floorplan:** Multi-zone asymmetric die modeled on optical microscope processor die photography — dense vertical-striped SRAM cache banks, central metallic bus spine, 4-level recursive BSP asymmetric logic cityscape, perimeter seal ring/bond pads, and angle-dependent thin-film diffraction iridescence.
- **Volumetric Chladni Sand Dunes:** Tall `H = 0.084` 34° angle-of-repose slip-face ridges using a **Lipschitz-safe conservative heightfield raymarcher** (`gap / (|rd.y| + 2.95 * |rd.xz|)` + 7 binary refinement steps -> zero grazing crest serration down to `13°`), normal-space aeolian wind ripples, true 3D volumetric quartz grain (`hash13`/`vnoise3` -> zero vertical slope streaking), 14-step jittered IQ soft cast shadows, and low-relief rolling twilight dunes surrounding the chamfered wafer.
- **Orbit & Non-WebGL Fallback:** Persistent inertia pointer drag (`0.0°` drift on hold-release, zero snap-back) + WCAG 2.1.1 keyboard orbit (`Arrow` keys + `R` reset) + `Pause/Resume` (`>= 44×44px`). When WebGL2 is unavailable, `draw3DCanvasFallback()` renders a directional-lit `68×68` 3D isometric wafer with etched die lines (never a flat 2D box).
- **Terminal Parity Specimen:** Column-exact 76-col clean architectural ASCII wafer schematic (no noisy `@%#*+=` density backgrounds) paired with a live `2×4` Unicode Braille Chladni field.

### 7.3 Public Surface Copy & Installer Standards

- **Public copy hygiene:** Never expose internal agent/build constraints, PR numbers, `ABBA` / `receipts` internal governance jargon, or developer handoff notes in user-facing website copy (`index.html`, `app.js`, `benchmarks.json`).
- **Hardened zero-privilege installers:** `install.sh` (pure POSIX `#!/bin/sh`, `shellcheck -s sh` clean, `umask 022`, absolute non-system path guard, pre-extract tar-slip + symlink/device check, HTTPS-only redirects, optional `--sha256` pin, atomic staging swap) and `install.ps1` (`Assert-SafePath`, `Assert-HttpsUrl`, TLS 1.2/1.3, `[System.IO.Compression.ZipFile]` pre-extract Zip-Slip guard, `-Sha256` pin, atomic staging swap).
- **Verification gate:** `@kyanitelabs/tastecheck@2.0.1 audit --no-profile` EXIT `0` (`SHIP`, `0` FAIL, `0` WARN across dark/light, `320px`, `400%` zoom, `prefers-contrast: more`, and `forced-colors: active`) + `python3 tools/sandrune/preflight_check.py`.
