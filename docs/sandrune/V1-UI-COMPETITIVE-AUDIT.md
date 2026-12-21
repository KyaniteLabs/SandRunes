# SandRunes v1.0 UI Competitive Audit & Polish Plan (Reassessed Against the New Website Design System)

**Date:** 2026-12-21  
**Branch:** `v1-ui-polish-design-audit` (read-only audit against `github/main` + standalone `sandrunes-site`)  
**True Canonical Design System Evaluated:** **SandRunes v6.2 Website Design System** (`sandrunes-site`: *Kyanite Dichroic Obsidian* dark + *Sun-Bleached Silica Gypsum & Prussian Kyanite Photomask* light, 3D ray-marched Chladni wafer, `10px/6px` concentric radii, `1.5px` dichroic focal rim, hairline-ruled architectural index, 76-col ASCII + 2x4 Braille parity).  
**App Migration Context:** Commit `918a597` (`feat(ui): port Web GUI, TUI, Waybar, iOS & Android to v6.2 Pale Silica + Kyanite design system (alpha) (#282)`) was an **alpha token port** onto the legacy v6.0 ASCII/copper app skeleton — the apps are actively moving *to* the Website's design system and have not yet completed that migration.

---

## Executive Verdict

Zooming out and comparing **SandRunes' NEW Website Design System (`sandrunes-site`)** directly against the entire local-AI and developer-instrument landscape reveals a crisp strategic truth:

1. **On Brand Distinctiveness, Material Craft & Dual-Theme Execution, SandRunes' NEW Design System ALREADY BEATS almost every inference competitor.**  
   LM Studio, Cherry Studio, and vLLM live in generic dark-indigo SaaS slate; Ollama and Open WebUI rely on monochrome starkness; Jan and GPT4All skew consumer-playful; Exo Labs is raw terminal prose. SandRunes' **Kyanite Dichroic Obsidian** (`#0B0E12`) + **Sun-Bleached Silica Gypsum** (`#F5F1E6`), 3D ray-marched silica-on-silicon wafer, `1.5px` dichroic interference rim, hairline-ruled architectural index, and zero-black-box Light Mode sit in a league of their own — closer to **Teenage Engineering × Zed × ASML lithography instrumentation**.

2. **HOWEVER, even evaluating the NEW Website Design System at its best, competitors STILL beat it in 6 structural ways** — because the Website Design System is currently an **editorial showcase system**, not yet a complete **application workspace design system**:
   - **Accent governance blurs at app density:** Four bright mineral accents (`--petrol`, `--celadon`, `--chartreuse`, `--quartz`/`--sand`) all act as interactive/active highlights on the site (`chartreuse` active HW tabs, `petrol` active OS/suite tabs & CTAs, `celadon` hover CTA & tags). Scaled into a dense multi-pane app, 4 competing accents create visual noise vs. Zed/Linear/LM Studio's single primary action accent + strict semantic roles.
   - **Missing App-Shell & Workspace Primitives:** The website system defines zero app chrome tokens/patterns for a 3-pane workbench (collapsible thread rail, fluid chat canvas, collapsible Developer Inspector), `Cmd+K` command palette, bottom sheets, form controls/sliders, live VRAM pre-flight estimators, toast/error states (`--fault` isn't even defined in `sandrunes-site/styles.css`), or interactive node/layer-split graphs.
   - **Monospace Display Headings Don't Scale to Long-Form AI Chat Prose:** Using `JetBrains Mono` for all headings works great for editorial hardware specs, but inside multi-turn Markdown AI responses, humanist sans headings + `65–72ch` prose (LM Studio, Open WebUI, `llama-server` Svelte UI, Locally AI) are far faster to scan, reserving monospace strictly for instrument chrome, telemetry, and code blocks.
   - **Heavy Resting Borders at High Control Density:** `1px solid var(--line-hi)` (`#344659` / `#9C927E`) looks crisp on sparse landing-page pills, but wrapping 30+ app controls in full-contrast borders creates box fatigue compared to Zed/Linear/Vercel's quiet resting hairlines (`--line` / low-alpha shadow-as-border) that brighten only on hover/focus.
   - **Website Conversion & Proof Gaps:** Even on `sandrunes-site` itself, the `~472px` hero canvas pushes H1 + primary CTAs below the fold at `1280×800`, there are zero screenshots/interactive previews of the actual app surfaces, mobile nav vanishes completely below `860px` (no drawer), the hero install snippet isn't OS-auto-detected, and `benchmarks.json` mostly compares `v0.8.0` vs `v0.7.0` instead of head-to-head vs Ollama / stock `llama.cpp` / MLX.
   - **Half-Migrated Apps + Missing Daily-Driver Functionality:** Because the apps (`918a597` alpha port) still sit on the old v6.0 skeleton, they suffer BOTH legacy visual mismatches (0px ASCII boxes, `#asciiBg` gutter clutter, red-brown Chladni sand in Web GUI Light Mode, infinite mobile battery loops, collapsed TUI light palette) AND missing daily-driver table stakes (no Markdown/code blocks, no Stop button, no persistent chat history, no one-click model load/HF pull, read-only mobile settings, no Android Fleet Mesh parity).

---

## Visual & Code Grounding Inventory

- **New Canonical System Inspected Live (`1280x800` Dark & Light, all 5 Acts):** `sandrunes-site` (`index.html`, `styles.css`, `app.js`, `benchmarks.json`, `AGENTS.md`).
- **Alpha-Ported App Surfaces Inspected (Code + Live `1280×800` Dark/Light/Chat Captures):** `DESIGN-SYSTEM.md`, `DESIGN.md`, `tools/sandrune/ui_assets/index.html`, `tools/sandrune/ui_server.py`, `tools/sandrune/sandrune-tui`, `tools/sandrune/omarchy/waybar-sandrune.css`, `mobile/ios/Sources/SandruneKit/UI/`, `mobile/android/kotlin/tech/kyanitelabs/sandrune/ui/`.
- **Competitors Inspected Live (`1280×800`) & Researched:**
  - **Local Desktop/Web GUIs:** LM Studio (`lmstudio.ai` Bionic live demo + 0.3/0.4 workbench), Ollama (`ollama.com` + Desktop/CLI), Jan (`jan.ai` + Tauri app), Msty (`msty.ai` + Multiverse Split Chat), AnythingLLM, Cherry Studio, Open WebUI (`openwebui.com`), `llama.cpp` `llama-server` (SvelteKit + ShadCN WebUI), KoboldCpp, GPT4All, Exo Labs (`exolabs.net` + P2P cluster UI), LocalAI, WebLLM Chat.
  - **Mobile Local-LLM Apps:** PocketPal AI, Private LLM, Locally AI (by LM Studio / MLX), Enclave, Layla, MLC Chat.
  - **Engines & Technical Craft Benchmarks:** vLLM (`vllm.ai`), SGLang, Apple MLX, Hugging Face, Zed (`zed.dev`), Linear, Teenage Engineering (`teenage.engineering`), Raycast, Vercel (Geist).

---

## Part 1: Competitor Design Systems Deep Dive (Apps + Websites)

### 1.1 Color Systems & Light/Dark Execution

| System / Competitor | Dark Mode Palette & Surfaces | Light Mode Palette & Surfaces | Accent & Border Discipline |
| :--- | :--- | :--- | :--- |
| **SandRunes NEW System (`sandrunes-site`)** | Kyanite Dichroic Obsidian: `#0B0E12` bg, `#11161D` elev, `#070A0D` well, `#18202A` hover; warm ivory `#F4EFE2` ink. | Sun-Bleached Silica Gypsum: `#F5F1E6` bg, `#FAF8F1` elev, `#EAE4D4` well; ink `#12171D`. Zero black cavities. | 4 mineral accents (`#4BC2D6`/`#09586B` petrol, `#56D6B4`/`#08634B` celadon, `#CBE84E`/`#425900` chartreuse, `#EADBB8`/`#26323D` quartz) + `1.5px` `--dichroic` rim. *Gap: no `--fault` token yet; 4 accents compete in active states.* |
| **LM Studio (0.3/0.4/Bionic)** | Deep neutral carbon (`#0D0E11` / `#14161A`), whisper-thin `rgba(255,255,255,0.08)` dividers. | Clean neutral light surfaces matching macOS/Windows system chrome. | Single indigo primary CTA (`#5B5CE6`); semantic green/amber/red strictly gated to VRAM Hardware Guard. |
| **Ollama (Desktop & Web)** | Native charcoal/zinc dark mode with OS vibrancy. | Pure gallery white `#FFFFFF` + `#111111` ink + monochrome line illustrations. | Maximum monochrome restraint; zero ornamental color. |
| **Jan / Msty / Cherry Studio / Open WebUI** | Calm neutral slate (Jan, Cherry) or stark `#000`/`#FFF` editorial contrast (Open WebUI). | Msty uses crisp `#FAFBFD` subtle dot-grid + cobalt `#3B5BDB`; Jan separates playful marketing (`#568CE2` sky + mint) from calm neutral app chrome. | App chrome stays low-saturation so user content, code blocks, and model outputs dominate. |
| **PocketPal / Locally AI / Private LLM (Mobile)** | True OLED-friendly dark (`#000`/`#121214`), zero animated background canvases. | Crisp iOS HIG / Material 3 light sheets for outdoor readability. | Semantic status pills only (Metal/MLX/Vulkan, RAM fit green/amber/red). |
| **Zed / Linear / Raycast / Vercel / Teenage Engineering** | Tinted obsidian (`#07080A`–`#0F0F13`) + **shadow-as-border** (`0 0 0 1px rgba(255,255,255,0.08)`). Zed uses whisper-quiet drafting hairlines with tiny diamond corners. | Vercel Geist (`#FAFAFA`/`#171717`); Teenage Engineering matte molded gray hardware panels with hairline schematic icons. | Strictly **one** high-signal accent; hover/focus shifts border luminance smoothly instead of boxing every control heavily. |

### 1.2 Typography & Tabular-Data Hierarchy
- **Prose vs. Instrumentation Split:** Leading local-AI apps (**LM Studio, Jan, Open WebUI, `llama-server` Svelte UI, Locally AI, Zed Delta**) set chat responses and Markdown headings in crisp **humanist sans** (`Inter`, `SF Pro`, `Geist Sans`, `IBM Plex Sans`) at `1.55–1.65` line height and `65–72ch` width, while reserving **monospace** (`JetBrains Mono`, `Geist Mono`, `SF Mono`, `tabular-nums`) for code blocks, token counts, `t/s`, VRAM footprints, and keybind badges (`Cmd+K`).
- **3-Tier Model Metadata Hierarchy (LM Studio, Hugging Face, PocketPal):** Bold model family name -> compact mono quant/size badges (`Q4_K_M`, `4.8 GiB`, `GGUF`/`MLX`) -> subtle capability tags (`Vision`, `Tools`, `Reasoning`).

### 1.3 Layout, Density & Navigation Architecture
- **Universal 3-Pane Desktop Workbench (LM Studio Bionic, Jan, Open WebUI, Cherry Studio, `llama-server`, Zed):**
  1. **Left Rail + Collapsible Thread Sidebar (`56px` + `240px`):** Mode rail + searchable conversation history / Projects + `New Chat`.
  2. **Center Fluid Canvas (85%+ vertical height):** Clean conversation stream + top model selector pill + pinned bottom composer always visible above the fold.
  3. **Right Collapsible Developer Inspector (`300–340px`):** Off by default for casual chat; reveals sampling params, system prompt, live VRAM/context meter, MCP tools, or live Code/Artifact preview when toggled.
- **Mobile First-Class Chat Shell (PocketPal, Locally AI, Private LLM, Enclave):** Launches straight into Chat with a compact single-row top bar (History Drawer | Model Picker Pill | New Chat), edge-to-edge scrolling messages, pinned composer (Mic + Attach + Send/Stop), and native bottom sheets for model switching/settings.

### 1.4 Onboarding & First-Run Model Discovery / Download UX
- **Zero-CLI First Run:** Ollama Desktop auto-detects GPU and runs a silent menu-bar daemon; LM Studio provides an in-app **Discover** browser over Hugging Face with **Hardware Guard fit badges** *before* download; PocketPal AI, Locally AI, and Private LLM provide curated mobile catalogs + direct Hugging Face GGUF search with pause/resume chunked download progress and RAM badges (`6GB+`, `8GB+`).

### 1.5 Chat, Streaming, Thinking-Trace, Code-Block & Tool-Call Rendering
- **Non-Negotiable Table Stakes (`llama-server` Svelte UI, LM Studio Bionic, Open WebUI, Jan, Cherry Studio, PocketPal):**
  - **Streaming Markdown + Syntax-Highlighted Code Blocks** with language header, sticky one-click **Copy**, tables, and KaTeX math (`llama-server`, Open WebUI, LM Studio).
  - **Morphing Stop (`■`) Button** during active generation.
  - **Structured Reasoning & Tool Cards:** Collapsible thinking block with live elapsed timer (`Worked for 15s` in LM Studio Bionic; `Thought 2 times, read 1 file` in Zed Delta) + collapsible tool/MCP call cards.
  - **Per-Message Actions & Branching:** Copy Markdown, Regenerate, Edit & Fork Branch (`< 1/2 >` tree in `llama-server` and Open WebUI), Delete.
  - **Multimodal & Smart Paste:** Drag-and-drop/paste images (capability-gated to VLMs), PDFs (text or page-as-image in `llama-server`), and automatic file-chip conversion for long pastes.

### 1.6 Hardware, VRAM, Roofline & Thermal Telemetry UX
- **Interactive Pre-Flight Guard (LM Studio 0.3/0.4):** Dragging Context Length, GPU Layers, or KV Quantization dynamically recalculates segmented VRAM + RAM bars *before* loading weights.
- **Visual Distributed Topology (Exo Labs):** Real-time P2P cluster map showing discovered machines, link type (Thunderbolt RDMA / LAN / Wi-Fi), and ring/layer sharding allocations, paired with `exo-bench` bottleneck tracing.
- **One-Tap On-Device Benchmark (PocketPal AI):** Built-in `pp t/s` + `tg t/s` + memory test on the user's actual phone/tablet.

### 1.7 Empty, Loading, Error States & Motion
- **Empty:** Single focused starter prompt set or 1-click "Choose / Download Model" CTA right in the canvas — never a wall of CLI instructions.
- **Loading:** Deterministic tensor-load / download progress bar with Cancel.
- **Error:** Inline actionable remediation buttons (`[Lower Context to 4k]`, `[Switch KV to q4_0]`) preserving user drafts.
- **Motion & Keyboard (Raycast, Linear, Zed, Teenage Engineering):** `Cmd+K` universal command palette, inline shortcut keycaps (`Z`, `D`, `Cmd+Enter`), `120–150ms` mechanical transitions, and **zero** continuous background animation loops behind reading surfaces.

### 1.8 Public Website Hero, Install, Benchmarks & Trust Cues
- **Above-the-Fold Discipline (LM Studio, Ollama, Jan, Zed, Open WebUI):** H1 + subhead + OS-detected primary CTA + visual product glimpse all sit cleanly inside `1280×800`.
- **Product Proof & Trust:** Live interactive demo (LM Studio Bionic), side-by-side real app screenshots (Zed), live GitHub star/download counters (Ollama `190.9K`, Jan `7.4M+`, Open WebUI `563K+`), browseable model library (Ollama `/models`), and head-to-head cross-engine benchmark suites (SGLang vs vLLM).

---

## Part 2: Brutally Honest Gap Analysis

### Layer A — Where Competitors STILL Beat SandRunes' NEW Website Design System (`sandrunes-site`)

Even once every app finishes migrating to the Website's v6.2 design system, **the new design system itself has 8 structural gaps** that competitors currently execute better:

| # | Gap in the NEW Website Design System | Concrete Evidence (`sandrunes-site` / `DESIGN-SYSTEM.md`) | How Competitors Do It Better | Severity |
| :- | :--- | :--- | :--- | :--- |
| **A1** | **Too Many Competing Active Accents (No Single Primary Action Owner)** | `styles.css` uses `--chartreuse` for active HW tabs (`hw-tab[aria-selected=true]`) and active mode buttons, `--petrol` for active OS/suite tabs AND `.cta-primary`, `--celadon` for `.cta-primary:hover` AND inline code/tags, and `--quartz` for headings/code. | **LM Studio, Zed, Linear, Raycast, Vercel** assign strictly **1 primary action/selection accent** and reserve secondary hues strictly for semantic status (healthy/verified vs peak/warning vs error). | **P0** |
| **A2** | **Missing App-Workspace & Form Component Grammar** | `sandrunes-site/styles.css` has **no `--fault` error token**, no app-shell layout (left thread rail + center canvas + right inspector), no `Cmd+K` modal, no input/slider/toggle/sheet/toast primitives, and no interactive VRAM pre-flight bar. | **LM Studio, Zed, Open WebUI, Linear** define complete interactive control grammars (sliders, drawers, splitters, menus, command palettes, error recovery banners) that feel native to one system. | **P0** |
| **A3** | **Monospace Headings Don't Work for Conversational Markdown** | Website sets all `h1`/`h2`/`h3` in `JetBrains Mono` (`--font-display`). Great for hardware specs; fatiguing inside multi-turn AI chat responses and long mobile reading. | **LM Studio, Open WebUI, `llama-server`, Locally AI** keep AI prose + Markdown headings in crisp humanist sans (`IBM Plex Sans` / `SF Pro`) and reserve monospace strictly for telemetry, labels, and code blocks. | **P0** |
| **A4** | **Full-Contrast Borders (`--line-hi`) Feel Heavy at App Control Density** | Nearly every pill, tab, card, and button in `styles.css` uses `border: 1px solid var(--line-hi)` (`#344659` / `#9C927E`). Fine for 10 landing-page buttons; noisy for 40+ app controls. | **Zed, Linear, Vercel** use quiet resting hairlines (`--line` / low-alpha shadow-as-border) and promote border contrast to `--line-hi` / `--petrol` only on hover, active, or `:focus-visible`. | **P1** |
| **A5** | **Website Hero Pushes Headline & CTAs Below the `1280×800` Fold** | Verified in live Dark & Light captures: `#cymaticsCanvas` (`clamp(330px, 43vw, 472px)`) + `64px` masthead consumes `~540px`, clipping `.hero-cta-row` and `.hero-meta` off-screen on standard laptops. | **LM Studio, Ollama, Jan, Zed, Open WebUI** keep H1 + subhead + OS-detected CTA + product preview cleanly visible inside `1280×800`. | **P0** |
| **A6** | **Website Has Zero Visual Proof of the Actual Product Apps** | `sandrunes-site` shows the 3D wafer + ASCII schematic, with **zero screenshots or interactive demos** of the Web GUI, TUI, Mesh Deck, Waybar, or iOS/Android apps. | **LM Studio** embeds an interactive 3-pane demo right under the hero; **Zed** puts twin real app windows above the fold; **Jan** shows the app window peeking into the hero. | **P0** |
| **A7** | **Website Mobile Nav Disappears Completely (`< 860px`) & Hero Install Ignores OS** | `styles.css:1221` hides `.site-nav { display: none; }` with no hamburger/drawer. `app.js:1416` detects OS only for Act V, leaving the hero install bar (`index.html:122`) hardcoded to Linux `curl` on macOS/Windows. | **LM Studio, Jan, Ollama** auto-detect OS right on the primary hero CTA and provide full mobile navigation. | **P0** |
| **A8** | **Benchmarks Compare Self-to-Self (`v0.8.0` vs `v0.7.0`) & Lack Model Fit Discovery** | `benchmarks.json` is pinned to `v0.8.0` and compares most Steam Deck/M4/Intel rows against `v0.7.0` instead of **Ollama, stock `llama.cpp`, or MLX**; no interactive "What runs on my GPU?" calculator or OpenAI drop-in snippet. | **Ollama (`/models`), LM Studio (`/models`), SGLang/vLLM** offer browseable model compatibility + head-to-head cross-engine numbers + copyable API drop-ins. | **P1** |

---

### Layer B — Unfinished App Migration (`918a597` Alpha Port) & Live iPadOS Build 90 Disconnects

Live CEO comparison between `sandrunes.kyanitelabs.tech` and iPadOS Build 90 confirmed **6 structural disconnects** shared across the alpha-ported apps (iOS/iPadOS, Android, Web GUI, TUI, Waybar):
1. **Token-only skin over legacy v6.0 shell:** `SandruneMobileAppView.swift:36` still reads `Silica Reticle v6.0`; layout, chrome density, hero craft, typography, and accent roles stayed on v6.0.
2. **Accent hierarchy inversion (biggest Dark Mode visual break):** Website uses `#4BC2D6` petrol for interactive chrome/reticles, `#56D6B4` celadon for verified state, `#CBE84E` chartreuse as a surgical laser-etch spark, and `#EADBB8` quartz as warm silica highlight. The apps remapped old `accentCopper` -> `#EADBB8` beige/cream and bound `.tint(theme.accentCopper)`, primary buttons, active nav indicators, and active borders to flat beige!
3. **Hero craft mismatch:** Website's calm monumental 3D wafer + volumetric Chladni dunes vs. cramped `228pt` 2D sine-wave banner + arc dial + flat dot-scatter box in `SiliconRoofGaugeView.swift` / `ChladniWaveView.swift` and brown-tinted 2D plate in Web GUI.
4. **Background noise vs. quiet obsidian/gypsum canvas:** Website uses calm flat `#0B0E12` / `#F5F1E6` with `1px` hairline dividers; apps draw animated `SilicaAsciiBackground` / `#asciiBg` behind nested cards and tinted fills (`copperSoft`).
5. **Brand mark & typography mismatch:** Website uses the custom S-rune reticle mark (petrol corner brackets + chartreuse S-trace + quartz/celadon vias) + `SANDRUNES by KyaniteLabs` + mono display/wordmark + numbered architectural sections (`01 //`); apps use generic `WaferRune` + `MTL` badge + system sans headlines.
6. **Unthemed stock OS modals:** Add Peer modal (`SandruneMobileAppView.swift:120-150`) falls back to stock SwiftUI `Form`, `.red`, and `.secondary`.

Because the 5 app surfaces have only received an alpha color-token pass on top of the legacy v6.0 skeleton, they lag **both** competitors **and** SandRunes' own new Website Design System:

| Surface | Legacy v6.0 Visual Leftovers (Not Yet Migrated to Website System) | Daily-Driver UX Gaps vs. Competitors |
| :--- | :--- | :--- |
| **Local Web GUI** (`ui_assets/index.html`, `ui_server.py`) | Sharp `0px` `* 0` borders (`tools/sandrune/ui_assets/index.html:102-135`), busy `#asciiBg` gutter canvas, 3-deep `+-- [ ... ] --+` ASCII rails, flat 2D Chladni plate with **red-brown sand `[132,56,18]` & orange border `#C4843E`** in Light Mode (`tools/sandrune/ui_assets/index.html:855-866`), broken `--well-bg` + orange fill in Evolve canvas (`tools/sandrune/ui_assets/index.html:1098-1114`), `SETTLING`/`SETTLED` rail contradiction, `max-width: 1040px` narrow trap, full `innerHTML` teardown on every `paint()`. | Opens on static Steam Deck benchmark instead of Chat; Chat composer pushed **below fold at `1280x800`**; **raw plain-text replies** (no Markdown, syntax highlight, or copy-code); **no Stop button**; **no persistent threads**; no branching/regenerate/attachments; Models tab only copies CLI strings (no Start/Load/Stop or HF pull); no live sampling/KV/context sliders; no `Cmd+K` palette. |
| **iOS / iPadOS SwiftUI** (`mobile/ios/.../UI/`) | `SilicaCardModifier` ignores `cornerRadius` and draws `0px` ASCII `+` boxes clashing with `12pt` rounded bubbles & `Capsule()` pills (`mobile/ios/Sources/SandruneKit/UI/SilicaTheme.swift:377`); infinite 15fps `SilicaAsciiBackground` + infinite 25fps `ChladniWaveView` loop (`mobile/ios/Sources/SandruneKit/UI/ChladniWaveView.swift:214`) draining battery & violating D3/WCAG 2.2.2. | Plain `Text()` replies (no Markdown/code copy); no Stop button; single ephemeral chat; **read-only Settings** (`mobile/ios/Sources/SandruneKit/UI/SandruneMobileAppView.swift:2001-2038`); Files-only `.gguf` import (no in-app HF GGUF download); no iPad keyboard shortcuts or App Intents. |
| **Android Compose** (`mobile/android/.../ui/`) | Same `0px` `silicaAsciiFrame` vs `12dp` bubble mismatch + infinite 15fps `SilicaAsciiBackground` + infinite 25fps `ChladniWaveCanvas` loop (`mobile/android/kotlin/tech/kyanitelabs/sandrune/ui/ChladniWaveCanvas.kt:173`). | All iOS gaps **PLUS** defaults to `SILICON` tab showing hardcoded Steam Deck `84.6 GB/s` numbers (`mobile/android/kotlin/tech/kyanitelabs/sandrune/ui/SandruneMobileState.kt:107-138`) AND completely lacks iOS's Fleet Mesh peer picker & Add Host flow. |
| **Terminal TUI** (`tools/sandrune/sandrune-tui`) | Light-mode 256-color palette bug (`tools/sandrune/sandrune-tui:2666`) maps accent, ok, warn, err, and meta all to identical color `24`. | No dedicated Chat view (stuck in 2-line ticker inside `[c]` Code Mode overlay); `[Enter]` on Models does nothing (cannot launch/serve/chat a model from TUI). |
| **Omarchy Waybar** (`waybar-sandrune.css`) | Hardcoded bright chartreuse `#CBE84E` text on `.warn` (`tools/sandrune/omarchy/waybar-sandrune.css:26`) fails contrast on light Waybar bars. | Only 3 coarse classes (`idle`, `active`, `warn`); no distinct `0x6f` or `mesh` visual states. |

---

## Part 3: Prioritized v1.0 Design System Extension & Surface-by-Surface Plan

### Step 0: Upgrade the Canonical v6.2 Design System Itself (Before Migrating Apps)
Extend the Website's v6.2 Pale Silica + Kyanite Photolithography system (`DESIGN-SYSTEM.md` + `sandrunes-site/styles.css`) from a marketing system into a **complete cross-platform App + Web Design System**:
1. **Strict Single-Owner Accent Grammar (Kills 4-Accent Noise):**
   - **Primary Interactive / Active Selection (`--petrol`: `#4BC2D6` dark / `#09586B` light):** Primary CTAs, active tabs/nav rail, active sliders, focus links.
   - **Verified / Healthy / Online (`--celadon`: `#56D6B4` dark / `#08634B` light):** Roof floor/goal pass, `FITS_CLEAN`, online peers, active `0x6f` lock.
   - **Peak Signal / Telemetry Highlight (`--chartreuse`: `#CBE84E` dark / `#425900` light — capped at `<= 2%` area):** Measured speedup gains, active streaming pulse, Chladni peak crests — *not* generic tab outlines.
   - **Neutral Mineral Accent (`--quartz` / `--sand`: `#EADBB8` / `#DFC896` dark, `#26323D` light):** Sand dunes, wafer traces, secondary numeric emphasis.
   - **Canonical Fault Token (`--fault`: `#F26B7A` dark / `#B4233C` light + `--fault-soft`):** Added to `sandrunes-site` and shared 1:1 across all 6 surfaces for OOM risk, errors, and destructive actions.
2. **Quiet Resting Borders + Concentric Radii (`10px` outer / `6px` inner & controls):**
   - Resting app chrome uses quiet hairline `--line` (`#212C38` / `#CFC6B2`); `--line-hi` (`#344659` / `#9C927E`) and `--petrol` activate on hover/selected/focus; `1.5px` `--dichroic` interference rim reserved strictly for **1 focal hero/active-die surface per view** (never plastered on every box).
   - Retire legacy v6.0 `0px` ASCII `+---+` borders and animated `#asciiBg` page backgrounds across Web GUI, iOS, and Android.
3. **Typography Split for Apps:**
   - **Instrument Chrome, Telemetry, Tables, Code, Runes:** `JetBrains Mono` / `SF Mono` (`tabular-nums lining-nums`).
   - **AI Chat Prose & Markdown Headings (`h1..h4` inside chat):** `IBM Plex Sans` / `SF Pro` (`68ch` max measure, `1.6` line height) for effortless long-form reading.
4. **Canonical App Primitives Added to `DESIGN-SYSTEM.md`:**
   - 3-Zone App Shell (Left Rail + Fluid Canvas + Collapsible Silicon Inspector), `Cmd+K` Command Palette, Streaming Markdown + Code-Block Card + Timed `<thinking>` Drawer, Interactive Pre-Flight VRAM/UMA Allocation Slider Bar, and Finite `6.0s` Damped Acoustic Chladni Plate (zero idle CPU/battery burn).

---

### Surface-by-Surface Execution Plan (3 Waves)

#### Wave 1 — Complete the Migration on Web GUI + Upgrade Website & Waybar (P0)
1. **Local Web GUI (`tools/sandrune/ui_assets/index.html` + `tools/sandrune/ui_server.py`):**
   - **Rebuild onto the New Website v6.2 Design System** (exact obsidian/gypsum surfaces, `10px/6px` radii, quiet `--line` hairlines, `1.5px` `--dichroic` rim on active Silicon plate, Prussian kyanite/celadon Chladni palette in Light Mode — zero brown/orange, zero `#asciiBg`, zero `* 0` sharp ASCII boxes, staying `< 280 KB` zero-CDN single-file).
   - **3-Zone Chat-First Workbench:** Fluid full-viewport shell (`max-width: 1600px`) with collapsible left Thread/Nav sidebar (`Chat`, `Models`, `Mesh`, `Silicon/Fleet`, `Evolve`), 85%-height center Chat canvas (top active model/fleet pill + live `t/s` + pinned bottom composer immediately above the fold), and collapsible right **Silicon Inspector** (compact interactive Chladni plate, live DRAM roof & VRAM/KV bar, sampling/context/KV sliders, `Auto Code Mode` & `MCP` toggles, `Sandbox Python` mode).
   - **Full Chat Craft:** Zero-dep streaming Markdown + syntax-highlighted code blocks with sticky Copy, morphing **Stop (`■`)** button, persistent multi-thread history, per-message Copy/Regenerate/Edit-and-Branch (`< 1/2 >`), image/text drag-and-drop & Smart Paste, and `Cmd+K` command palette.
   - **Actionable Models & Mesh:** One-click **Load / Unload** local GGUFs + **Discover & Pull** from Hugging Face with live Hardware Guard pre-flight VRAM estimator; incremental DOM updates (no full `#stage.innerHTML` wipe); upgraded Mesh SVG topology with layer-split visualization.
2. **Standalone Public Website (`sandrunes-site`):**
   - **Fix `1280×800` Above-the-Fold Geometry:** Tune `#cymaticsCanvas` height (`clamp(250px, 34vh, 360px)`) so H1 + subhead + OS-auto-detected install bar + primary CTAs sit cleanly above the fold.
   - **Unify Accent Grammar:** Apply the strict single-owner accent rule (`--petrol` for all active tabs & CTAs, `--chartreuse` strictly for measured speedup metrics) + add `--fault` token for parity.
   - **Add Mobile Navigation Drawer (`< 860px`)** + **OS-Auto-Detected Hero Install Bar** + **OpenAI Drop-In Snippet** + **Interactive "What Runs on My GPU?" Estimator**.
3. **Omarchy Waybar (`tools/sandrune/omarchy/waybar-sandrune.css`):**
   - Fix `.warn` contrast (`color: @foreground` on soft crimson tint), align radii & accent grammar with v6.2, and add distinct `coopmat` (`0x6f`) and `mesh` states.

#### Wave 2 — Migrate iOS/iPadOS & Android onto the Unified v6.2 System + Daily-Driver Parity (P0)
1. **Visual & Battery Migration (`SilicaTheme.swift/.kt`, `ChladniWaveView.swift` / `ChladniWaveCanvas.kt`):**
   - Retire `0px` ASCII corner frames and infinite 15fps `SilicaAsciiBackground` loops — adopt clean `10pt`/`6pt` concentric surfaces, quiet hairline borders, single `--petrol` primary accent, and static 0-CPU substrate.
   - Enforce **D3 finite `6.0s` Chladni settling** (`0` idle CPU/battery wakeups after settle).
2. **Daily-Driver Chat, Models & Settings Parity:**
   - Default both apps to **Chat** (with guided first-run card when no model is installed).
   - Native streaming Markdown + code-block Copy cards + morphing **Stop (`■`)** button + persistent multi-thread conversation history (drawer on phone, `NavigationSplitView` sidebar on iPad/tablet) + iPad keyboard shortcuts (`Cmd+N`, `Cmd+Enter`, `Esc`).
   - Curated **In-App Model Hub + Direct Hugging Face GGUF Downloads** with resumable progress, SHA-256 checks, and RAM-fit badges (keeping `Import GGUF` secondary).
   - **Live Editable Settings** (Context, Max Tokens, Temperature/Top-P + `Auto-Sampling`, KV Cache Quant, GPU Layers, System Prompt) wired to live **Jetsam / UMA Memory Rail** recalculation.
   - Remove hardcoded Steam Deck `84.6 GB/s` Android telemetry -> add honest **"Run Local Roof Benchmark"** action + bring iOS's **Fleet Mesh Peer Switcher & Add Host** to Android.

#### Wave 3 — TUI Polish + Live Website Product Proof + Full TasteCheck Gate (P1)
1. **Terminal TUI (`tools/sandrune/sandrune-tui`):**
   - Fix light-mode 256-color palette (`sandrune-tui:2666`) with distinct semantic ANSI-256 indices matching the Website's Sun-Bleached Gypsum light theme (`24` petrol, `29` celadon, `58`/`100` chartreuse/olive, `124` crimson).
   - Add dedicated `[6] Chat` scrollable view + actionable `[Enter]` Serve/Chat on Models view + `[t]` live theme toggle.
2. **Website Visual Product Showcase & v1.0 Head-to-Head Benchmarks (`sandrunes-site/`):**
   - Capture crisp Dark + Light screenshots of the newly migrated **Web GUI**, **TUI**, **Mesh Deck**, and **iOS/Android** apps and add a tabbed **"Every Surface, One System"** showcase right below the Hero (closing the LM Studio / Zed product-proof gap).
   - Refresh `benchmarks.json` to v1.0 head-to-head bars (**SandRunes vs Stock `llama.cpp`, Ollama, MLX**).
3. **Mandatory Verification Gates:**
   - `@kyanitelabs/tastecheck@2.0.1 audit` EXIT 0 (`SHIP`, `0` FAIL, `0` WARN) on both Web GUI and `sandrunes-site` across Dark/Light, `320px`, `400%` zoom, `prefers-contrast: more`, `forced-colors: active`; full `preflight_check.py`, `test_tui_design.py`, `test_ui_code_mode.py`, and mobile UI test suites.

---

*Zero product code has been modified. Ready to start **Step 0 + Wave 1** as soon as you approve this reassessed plan.*
