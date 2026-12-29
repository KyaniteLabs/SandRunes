# Design System -- SANDRUNES v6.2 ("Pale Silica Dunes & Kyanite Photolithography")

**Status:** approved
**Version:** 6.2 (Unified Website + App Workspace Architecture)
**Date:** 2026-12-21
**Governance:** `DESIGN.md` + `@kyanitelabs/tastecheck@2.0.1` (`design-system-interview` + `audit` EXIT 0 `SHIP`) + UI review (Two-Era Rubric v2) + regression checks
**Surfaces covered (1:1 unified contract across Website + all 5 App Surfaces):**
1. **Standalone Public Website** (`sandrunes-site/index.html`, `styles.css`, `app.js`) -- canonical visual expression
2. **Local Web GUI** (`tools/sandrune/ui_assets/index.html`, `tools/sandrune/ui_server.py`)
3. **Terminal TUI** (`tools/sandrune/sandrune-tui`)
4. **Omarchy Waybar HUD** (`tools/sandrune/omarchy/waybar-sandrune.css`, `tools/sandrune/sandrune`)
5. **Android Native GUI** (`mobile/android/kotlin/tech/kyanitelabs/sandrune/ui/`)
6. **iOS / iPadOS Native GUI** (`mobile/ios/Sources/SandruneKit/UI/`, iOS 16+)

---

## 1. The Thesis: Six References Unified Into One Inevitable Physical Reality

> **North star (one line):** *Sand-to-Silicon Lithographic Cymatics* -- wind-sculpted barchan desert dunes physically metamorphosing into close-up EUV photolithography silicon dies, carved with an original 45°/90° technological rune lexicon, animated by 3D height-mapped Chladni silica sand standing waves, and expressed identically across GUI and CLI via crafted Bayer 8×8 pixel art, monumental ASCII schematics, and 2×4 Braille / 2×2 Quadrant / 1/8th-block subpixel art.

**Why every single reference is physically load-bearing (not skin-deep theming):**
1. **SAND DUNES (`SiO2` raw mineral):** Quartz sand IS unrefined silicon. Wind-carved barchan slip-faces, warm backlit dune crests (`#EADBB8 -> #DFC896 -> #EADBB8 -> #18202A`), and desert-erg topography anchor both the dark bedrock horizon and the **Sunlit Desert Erg** light theme (`#F5F1E6`).
2. **TECHNOLOGICAL RUNES:** Zero fantasy cliches ("elder futhark", "grimoire"). An original **24×24 silicon-trace glyph alphabet** (`R01-R08+`) built strictly from 45°/90° chamfered Manhattan photolithography traces and bond-pad vias -- giving every hardware family (`AGX 0x6F`, `RDNA2`, `TURING`, `ANV`, `METAL`, `UEFI`), engine pass (`EVOLVE GF(2)`, `PRO-KV`, `ROOF 99.9%`), and local control (`CODE SECCOMP`, `VOICE LOCAL`) an unmistakable carved die sigil.
3. **CHIP PHOTOLITHOGRAPHY (Macro EUV/DUV Wafer Reticle):** Real multi-layer silicon reticle architecture: subtle SRAM cell substrate etch, M1-M4 Manhattan copper + EUV cyan interconnect buses with 45° elbows and via pads, perimeter copper wirebond arrays, optical Vernier alignment crosshairs (`⊕`), wafer-lot stamps (`LOT SR-V6 · RETICLE 0x6F`), and thin-film `SiO2` interference diffraction rim sheen (`#EADBB8 -> #EADBB8 -> #4BC2D6`). Never flattened into generic 1px SaaS cards (UI review Craftsmanship Preservation Check!).
4. **SAND CYMATICS (Physical 3D Height-Mapped Chladni Silica Plate):** Not sparse flat dots -- real directional desert-sunlit height-field accumulation `H(x,y) = exp(-(|Z(x,y)|/sigma)^2)` where piled quartz ridges catch warm sunlit gold on the windward face and cast crisp umber micro-shadows into dark monocrystalline silicon troughs. Harmonic mode `(m,n)` encodes real hardware truth: `(2,3)` Standby -> `(3,5)` Active Decode / Local Voice STT RMS -> `(4,5)` Roof Floor `>= 99.0%` LCB -> `(3,7)` Roof Goal `>= 99.9%` / `0x6f` Peak.
5. **ASCII ART:** Museum-grade, column-exact monumental CLI/TUI/README wafer-schematic banners (`SANDRUNES` etched block wordmark + 3-column subpixel inspection strip + `LC_ALL=C` pure-ASCII fallback).
6. **PIXEL ART & SUBPIXEL ART:** True nearest-neighbor (`1×/2×` integer scale) **Bayer 8×8 ordered-dithered pixel-art desert-to-silicon scenes** (barchan dunes parting to reveal glowing EUV silicon traces beneath a monolithic rune die) + **32×32 hardware die sprites** (`AGX 0x6F`, `CHLADNI`, `SR RUNE`), unified with **2×4 Unicode Braille (`⠀..⣿`)**, **2×2 Quadrant (`▖▗▘▝▚▞▙▛▜▟`)**, and **1/8th-block (`▏▎▍▌▋▊▉█`)** subpixel telemetry!

---

## 2. TasteCheck 2.0.1 Design System Interview (All 10 Canonical Dimensions)

| ID | Group | Commitment | Evidence & Product Consequence | Rejected Alternative | Confirmation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `reference` | orientation | **All 6 operator references fused:** Sand Dunes + Technological Runes + Macro Chip Photolithography + Height-Mapped Sand Cymatics + Monumental ASCII Art + Bayer 8×8 Pixel/Subpixel Art. | Directly honors every single reference named by Simon; visually impossible to mistake for any other AI tool. | Timid dark dashboard with a tiny wave thumbnail or generic fantasy runes. | confirmed |
| `personality` | orientation | **Tactile Silicon Instrument** · **Empirical & Measured** · **Elemental Monumentality**. | SandRunes proves hardware roofs (`99.0-99.9%` LCB) with formal Z3/SPIR-V receipts; the UI must feel like an ASML wafer microscope set in the desert. | Plush consumer chat bubbles, faux-Linear flat gray boxes, or neon cyberpunk slop. | confirmed |
| `aesthetic` | aesthetic | **Sand-to-Silicon Lithographic Cymatics** -- tactile-recessed obsidian basalt wafer wells (`#070A0D`), sunlit barchan dune strata, thin-film `SiO2` diffraction edges (`#EADBB8 -> #4BC2D6`), and carved reticle contact sheets. | Passes UI review Two-Era Rubric v2 (defeats both 2024 purple-gradient slop AND 2026 over-simplification flat-card slop). | Flat 1px `#0a0a0a` bento cards. | confirmed |
| `type` | aesthetic | **Zero-CDN Instrument Monospace Display + Geometric Humanist Body:** Display/Headings/Telemetry/Code/ASCII/Braille: `"JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace` (`tabular-nums lining-nums`); Body prose: `"IBM Plex Sans", "Space Grotesk", "DejaVu Sans", sans-serif` (offline local fallback, never generic bare `system-ui` headline tell). | Passes TasteCheck `resources` (zero external font CDN) AND `templateSlop` (no generic `system-ui` display tell); rock-steady live `t/s` and `GB/s` tables. | External Google Fonts or bare `system-ui` display headings. | confirmed |
| `color_mode` | aesthetic | **Full Dual-Theme Parity (ZERO Black Boxes in Light Mode, ZERO Cold Navy in Dark Mode):** `:root[data-theme="dark"]` **Obsidian Basalt Silica** (`#0B0E12`, OKLCH H=68 deg warm volcanic basalt matching Light Mode's desert mineral hue, glowing golden quartz on `#070A0D` obsidian silicon) + `:root[data-theme="light"]` **Full Sunlit Desert Erg** (`#F5F1E6` / ceramic `#FAF8F1` Chladni plate with **dark Prussian kyanite, celadon & chartreuse mineral sand**, desert-paper TUI `#FAF5EA`, daylight Bayer 8×8 sandstone monolith, blueprint ceramic `32×32` sprites — **explicit ban on giant black squares in Light Mode**) + `prefers-color-scheme` + `@media (forced-colors: active)` + `prefers-contrast: more`. **30 Canonical Tokens + 6 Soft Alphas**. | Measured `>= 4.51:1` AA on every interactive/accent token across all surfaces including `--well` (`>= 5.59:1` dark, `>= 5.15:1` light on `--bg`/`--surface`) and `>= 13.4:1` AAA on primary text & offset focus rings (`15.38-17.17:1` dark, `13.47-15.46:1` light) in BOTH themes. | Dark-only theme, cold blue-slate dark backgrounds, black wells pasted inside light mode, or low-contrast (`1.39:1`) focus rings. | confirmed |
| `density_shape` | composition | **Zone-tiered tactile density** -- commanding full-bleed Hero Sand-Wafer Plate; hairline-ruled reticle contact sheets (`1px` internal mask streets instead of disconnected floating cards); dense calibrated tables & Code Mode well. **Concentric radii:** outer `10px`, inner wells `6px` (`r_inner = max(0, r_outer - pad)`), standalone controls `6px`, `>= 44×44px` Web/iOS & `>= 48×48dp` Android tap targets. | Eliminates TasteCheck `templateSlop` ("uniform 3-card grid") and `tapTargets` failures while preserving rich hardware bevels/recesses. | Generic 3-card grids or `999px` pill CTAs. | confirmed |
| `structure_rhythm` | composition | **Photolithography Wafer-Die Reticle Grid (`4px/8px` scale):** Etched Reticle Topbar (Brand S-Rune + Live API + Theme toggle) -> Tab Rail (`Overview`, `Models`, `Fleet`, `Evolve`, `Code Mode`) -> Full-Bleed Dunes × EUV Wafer × Height-Mapped Chladni Hero -> Reticle Telemetry Strip -> Single-focus Workspace. Zero horizontal overflow at `320px` and `400%` zoom. | Clear hardware-first reading hierarchy on desktop (1440px), Steam Deck (1280×800), and mobile (390px/320px). | Multi-sidebar IDE bloat or centered marketing hero. | confirmed |
| `signature` | distinctiveness | **Real 9,000-Grain Stochastic Chladni Sand-on-Wafer Plate fused with Barchan Dunes & EUV Traces** (Web `<canvas>` + Android `Canvas` + iOS `SwiftUI Canvas`) + **Column-Exact 2×4 Braille / 2×2 Quadrant / 1/8th-Block Subpixel Art** (TUI & Web micro-telemetry). **ZERO cosmetic mode buttons:** harmonic mode `(m,n)` is driven strictly by real live telemetry (`(2,3)` idle, `(3,5)` streaming decode, `(4,5)` thinking trace / roof floor `>=99%`, `(3,7)` `0x6f` peak / roof goal `>=99.9%`, live mic RMS during STT) — every UI button MUST perform a real operational action. | Unmistakable living signature across all 5 surfaces that visually encodes empirical roof attainment, live inference/thinking state, and local voice RMS without fake aesthetic controls. | Decorative disconnected SVG backgrounds or cosmetic `(3,5)/(4,5)/(3,7)` mode buttons. | confirmed |
| `imagery_iconography` | distinctiveness | **Zero stock photos, zero emojis, zero external packs.** Three harmonized visual craft tiers: (1) `24×24` angular silicon-trace Technological Runes (`R01-R08+`), (2) `32×32` nearest-neighbor pixel-art hardware sprites + Bayer 8×8 pixel-art dune-to-silicon horizon, (3) `2×4` Braille + `2×2` Quadrant + `1/8th-block` + monumental ASCII art. | Every single art form Simon requested has an explicit, governed home and degrades cleanly to `LC_ALL=C` ASCII + `NO_COLOR=1`. | Stock icons or mismatched illustration styles. | confirmed |
| `motion` | motion | **WCAG 2.2.2 Safe Damped Acoustic Physics:** `140ms` crisp mechanical snaps on controls; Chladni sand settles along a **finite `6.0s` damped acoustic trajectory** onto resonant nodal crests and rests calm until hardware mode/telemetry changes or local voice STT is active, **plus explicit Pause/Resume toggle (`>= 44×44px`)**. Strict `prefers-reduced-motion: reduce` / `accessibilityReduceMotion` / `systemReduceMotion()` = **0 running frames** (immediate high-contrast static crest). | Satisfies WCAG 2.2.2 (Pause/Stop/Hide) + battery discipline on mobile/laptops + vestibular safety. | Infinite unpauseable 60fps loops. | confirmed |

---

## 3. Canonical Token Block (v6.2 Pale Silica + Kyanite; 30 Semantic Tokens + 6 Soft Alphas — 1:1 Across All 5 Platforms)

The 30 tokens comprise 24 colors, three radii and three font stacks. Six translucent colors support borders, shadows and state backgrounds.

```css
:root,
:root[data-theme="dark"] {
  --bg: #0B0E12;
  --surface: #11161D;
  --surface-hi: #18202A;
  --well: #070A0D;
  --die-bg: #070A0D;
  --die-ink: #F4EFE2;
  --die-ink-muted: #AAB6C2;
  --die-line: #212C38;
  --die-track: #344659;
  --ink: #F4EFE2;
  --ink-muted: #AAB6C2;
  --line: #212C38;
  --line-hi: #344659;
  --copper: #EADBB8;
  --copper-hot: #DFC896;
  --copper-soft: rgba(234, 219, 184, 0.14);
  --dune-gold: #DFC896;
  --dune-cream: #EADBB8;
  --dune-ochre: #CBE84E;
  --dune-umber: #18202A;
  --euv-cyan: #4BC2D6;
  --euv-cyan-soft: rgba(75, 194, 214, 0.14);
  --roof-ok: #56D6B4;
  --roof-ok-soft: rgba(86, 214, 180, 0.14);
  --fault: #F26B7A;
  --fault-soft: rgba(242, 107, 122, 0.14);
  --on-copper: #0B0E12;
  --focus-ring: #F4EFE2;
  --surface-rim: rgba(234, 219, 184, 0.18);
  --shade: rgba(0, 0, 0, 0.4);
  --r-outer: 10px;
  --r-control: 6px;
  --r-inner: 6px;
  --font-display: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace;
  --font-sans: "IBM Plex Sans", "Space Grotesk", "DejaVu Sans", sans-serif;
  --font-mono: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace;
}

:root[data-theme="light"] {
  --bg: #F5F1E6;
  --surface: #FAF8F1;
  --surface-hi: #E1DAC7;
  --well: #EAE4D4;
  --die-bg: #FAF8F1;
  --die-ink: #12171D;
  --die-ink-muted: #3C4752;
  --die-line: #CFC6B2;
  --die-track: #9C927E;
  --ink: #12171D;
  --ink-muted: #3C4752;
  --line: #CFC6B2;
  --line-hi: #9C927E;
  --copper: #09586B;
  --copper-hot: #08634B;
  --copper-soft: rgba(9, 88, 107, 0.11);
  --dune-gold: #425900;
  --dune-cream: #EADBB8;
  --dune-ochre: #425900;
  --dune-umber: #18202A;
  --euv-cyan: #09586B;
  --euv-cyan-soft: rgba(9, 88, 107, 0.11);
  --roof-ok: #08634B;
  --roof-ok-soft: rgba(8, 99, 75, 0.11);
  --fault: #B4233C;
  --fault-soft: rgba(180, 35, 60, 0.11);
  --on-copper: #FAF8F1;
  --focus-ring: #12171D;
  --surface-rim: rgba(255, 255, 255, 0.88);
  --shade: rgba(18, 23, 29, 0.10);
  --r-outer: 10px;
  --r-control: 6px;
  --r-inner: 6px;
  --font-display: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace;
  --font-sans: "IBM Plex Sans", "Space Grotesk", "DejaVu Sans", sans-serif;
  --font-mono: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace;
}
```

---

## 4. Cross-Platform Architecture & App-Workspace Primitives (v6.2 Unified Contract)

### Brand Identity vs. Instrument Chrome Cohesion
- **Tier 1 -- Immutable Brand Assets (never redrawn or recolored):** `assets/icon.png` (molten-amber 2x2 crystal core in a brushed-silver/gunmetal IC package) and `assets/sandrunes-hero.png` (bold `Chakra Petch` quartz-white `SAND` + gold `RUNES`, SHA-256 `7bc4b47d...`). The molten-amber core is the sole warm orange/amber jewel across the entire brand; never substitute improvised `[ S ]` wireframes, nested squares, or fake rune SVGs.
- **Tier 2 -- Instrument Chrome (`sandrunes.dev` v6.2 palette everywhere):** All product surfaces, `sandrunes.dev`, README/benchmark SVGs (`generate_benchmark_svgs.py` and `v1-readme-terminal-demo.svg`), and HyperFrames marketing videos frame Tier 1 assets in the exact v6.2 Obsidian Basalt / Sunlit Desert Erg tokens (`--bg`, `--surface`, `--well`, `--line`, `--petrol`, `--celadon`, `--chartreuse`, `--sand`, `10px/6px` radii, `JetBrains Mono` telemetry/code + `IBM Plex Sans` prose). Brand wordmarks always use **plural `SANDRUNES`** in font-derived `Chakra Petch Bold` outlines (two-tone `SAND` in `--ink` + `RUNES` in `--sand` / `--dune-gold`, never old singular `SANDRUNE` lockups) paired with the real `assets/branding/sandrune-64.png` (`icon.png`), never cartoon vector approximations.

### Single-Owner Accent & Border Grammar (Zero 4-Accent Visual Noise)
- **Primary Interactive / Selection (`--euv-cyan` Petrol `#4BC2D6` dark / `#09586B` light):** Active navigation tabs, primary CTAs, active sliders, focus links, and selected items.
- **Verified / Healthy / Roof Pass (`--roof-ok` Celadon `#56D6B4` dark / `#08634B` light):** Floor/goal attainment, `FITS_CLEAN`, online mesh peers, active `0x6f` lock.
- **Peak Signal / Gain (`--dune-ochre` Chartreuse `#CBE84E` dark / `#425900` light, `<= 2%` area):** Measured benchmark speedups, live streaming pulse, Chladni crest highlights -- never generic inactive chrome.
- **Neutral Mineral Silica (`--copper` / `--dune-gold` `#EADBB8`/`#DFC896` dark, `#09586B` light):** Quartz dune ridges, secondary die telemetry, optical ticks. **Explicit ban on brown/orange (`#C4843E`, `rgb(132,56,18)`, `#864220`) in all canvases and controls.**
- **Fault / Destructive / OOM (`--fault` `#F26B7A` dark / `#B4233C` light):** OOM risk, server errors, Stop/Cancel destructive emphasis.
- **Quiet Resting Hairlines & Concentric Radii:** Resting app surfaces use `--line` (`#212C38` / `#CFC6B2`) with `--r-outer: 10px` and `--r-control`/`--r-inner: 6px` everywhere (retiring legacy `0px` `* 0` sharp boxes and stacked `+--- [ ... ] ---+` chrome); borders brighten to `--line-hi` / `--euv-cyan` on hover/selection. Reserve the `1.5px` dichroic interference rim (`--dichroic`) for **one** focal die/hero surface per view. Zero noisy full-page animated background canvases behind readable prose.

### Typography Split (Instrument Chrome vs. Long-Form Chat Prose)
- **Instrument Chrome, Telemetry, Tables, Code, Runes:** `JetBrains Mono` / `SF Mono` (`tabular-nums lining-nums`).
- **AI Chat Prose & Markdown Headings (`h1..h4` inside conversations):** Humanist sans (`IBM Plex Sans` / `SF Pro`, `68ch` max measure, `1.6` line height) for low-fatigue scanning; fenced code blocks switch cleanly to monospace with language headers and sticky Copy buttons.

### Canonical App-Workspace Primitives (All 6 Surfaces)
- **3-Zone Desktop Workbench (`index.html`, `ui_server.py`):** Fluid widescreen layout (`max-width: 1600px`) with collapsible left Thread/Nav Rail + 85%-height center Chat Canvas (top active model/fleet pill, streaming Markdown + code-block copy, morphing Stop button, persistent threads, Edit & Branch, file/image paste, pinned bottom composer visible above `1280x800` fold) + collapsible right Silicon Inspector (Chladni wafer plate, live DRAM roof, interactive pre-flight VRAM/KV estimator, live sampling controls, Auto Code Mode & MCP toggles) + `Cmd+K` Command Palette. `< 150 KB` zero-CDN single-file bundle.
- **Terminal TUI (`sandrune-tui`):** Monumental `SANDRUNES` ASCII header + 2x4 Braille Chladni field + 2x2 Quadrant dune ridge + 1/8th-block VRAM/Roof bars + dedicated `[6] Chat` scrollable workspace + actionable `[Enter]` Serve/Chat in Models + distinct WCAG-legible light-mode 256-color semantic palette + `[t]` live theme toggle + `[p]` pause + `[c]` Code Mode + `[v]` local STT + `LC_ALL=C` & `NO_COLOR=1` fallbacks.
- **Omarchy Waybar (`waybar-sandrune.css`):** Concentric `10px` pale silica/kyanite reticle pill with theme-safe dark/light `.warn` contrast, distinct `idle`/`active`/`coopmat`/`mesh`/`warn` states.
- **Android Jetpack Compose (`mobile/android/.../ui/`) & iOS SwiftUI (`mobile/ios/Sources/SandruneKit/UI/`):** Strict 1:1 30-token + 6-alpha parity (`SilicaTheme.kt` & `SilicaTheme.swift`), concentric `10pt`/`6pt` surfaces (zero `0px` box clash, zero black boxes in Light Mode), static 0-CPU photolithography substrate backdrop, finite `6.0s` damped acoustic Chladni settling (zero idle battery drain), native Markdown + fenced code-block Copy cards, morphing Stop button, persistent multi-chat history, curated in-app Hugging Face GGUF downloader alongside `Import GGUF`, live editable Context/Tokens/Temperature/KV/GPU settings wired to the Jetsam/UMA memory rail, Fleet Mesh peer switching on BOTH iOS and Android, honest on-device roof benchmarking, iPad keyboard shortcuts, zero iOS 17-only APIs, `>= 48dp` / `>= 44pt` touch targets.
- **Standalone Public Website (`sandrunes-site/`):** Above-the-fold `1280x800` hero geometry with WebGL2 3D Chladni wafer + OS-auto-detected install bar, accessible `< 860px` mobile nav drawer, tabbed multi-surface product showcase, interactive hardware-fit model estimator, OpenAI drop-in snippet, and head-to-head `benchmarks.json` provenance.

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
| **D1** | **EUV Cyan Diffraction Accent (`#4BC2D6` / `#09586B`)** | Keep as a subtle, authentic `SiO2` thin-film photolithography reticle/alignment accent (`<= 10%` area) pairing with dominant Copper/Dune Gold (`>= 90%`). | Pure monochrome Copper + Sand Gold only (no EUV cyan highlight). |
| **D2** | **Pixel-Art Dune Monolith (`180×76 @ 2×`) placement** | Use as the iconic header/empty-state artwork in Web GUI (`Models`/`Evolve` empty states & About/Boot drawer), README hero option, and Android/iOS onboarding. | Keep pixel-art exclusively in the Evolve/About drawers and ASCII/Braille in TUI. |
| **D3** | **Chladni Animation Cadence (WCAG 2.2.2)** | Finite `6.0s` physical sand settling onto nodal crests + Pause/Resume button (`>= 44px`), re-excited on mode/telemetry change or live Voice STT RMS. | Continuous live loop with always-visible Pause/Resume button. |
| **D4** | **Implementation Rollout Scope** | Ship all 5 platforms together (Web GUI + Waybar + TUI + Android Compose + iOS SwiftUI) + CI TasteCheck dampener on each pull request. | Ship Web/Waybar/TUI first, Android/iOS second. |
| **D5** | **Streaming & Thinking Traces** | Live token-by-token streaming of BOTH collapsible `<thinking>` trace drawers (EUV cyan/verdigris rail, live tok + elapsed timer, strictly isolated from Code Mode execution) AND final answer tokens across Web GUI, TUI, Android, iOS, and Waybar phase pill (`aria-live="polite"`, live text with a static plate under reduced motion). | Show thinking traces collapsed by default until clicked. |
