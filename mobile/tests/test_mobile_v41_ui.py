#!/usr/bin/env python3
"""Deterministic structural, parity, and hygiene tests for SandRunes v6.0 Mobile GUIs."""

from __future__ import annotations

import ast
import os
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MOBILE_DIR = REPO / "mobile"
IOS_DIR = MOBILE_DIR / "ios"
ANDROID_DIR = MOBILE_DIR / "android"
IOS_UI_DIR = IOS_DIR / "Sources" / "SandruneKit" / "UI"
ANDROID_UI_DIR = ANDROID_DIR / "kotlin" / "tech" / "kyanitelabs" / "sandrune" / "ui"

IOS_REQUIRED_FILES = [
    IOS_UI_DIR / n for n in (
        "SilicaTheme.swift", "ChladniWaveView.swift", "SiliconRoofGaugeView.swift",
        "SandruneMobileState.swift", "SandruneMobileAppView.swift",
    )
]
ANDROID_REQUIRED_FILES = [
    ANDROID_UI_DIR / n for n in (
        "SilicaTheme.kt", "ChladniWaveCanvas.kt", "SiliconRoofGauge.kt",
        "SandruneMobileState.kt", "LocalSpeechDictation.kt", "SandruneMobileApp.kt",
    )
]

# Canonical v6.2 mobile palette (dark, light).
PALETTE = {
    "background": ("0B0E12", "F5F1E6"), "surface": ("11161D", "FAF8F1"),
    "surfaceHi": ("18202A", "E1DAC7"), "surfaceWell": ("070A0D", "EAE4D4"),
    "textPrimary": ("F4EFE2", "12171D"), "textMuted": ("AAB6C2", "3C4752"),
    "borderHairline": ("212C38", "CFC6B2"), "lineStrong": ("344659", "9C927E"),
    "accentCopper": ("EADBB8", "09586B"), "accentBright": ("DFC896", "08634B"),
    "sandGold": ("DFC896", "425900"), "euvCyan": ("4BC2D6", "09586B"),
    "roofVerified": ("56D6B4", "08634B"), "criticalRed": ("F26B7A", "B4233C"),
    "onAccent": ("0B0E12", "FAF8F1"), "textSecondary": ("AAB6C2", "3C4752"),
    "dieBackground": ("070A0D", "FAF8F1"), "dieTextPrimary": ("F4EFE2", "12171D"),
    "dieTextSecondary": ("AAB6C2", "3C4752"), "dieTextMuted": ("AAB6C2", "3C4752"),
    "diePanelTop": ("18202A", "FAF8F1"), "diePanelBottom": ("070A0D", "EAE4D4"),
    "dieDivider": ("212C38", "CFC6B2"), "dieTrackFill": ("344659", "9C927E"),
    "slcAmber": ("DFC896", "425900"), "slcBadgeText": ("DFC896", "425900"),
    "duneCream": ("EADBB8", "EADBB8"), "duneOchre": ("CBE84E", "425900"),
    "duneUmber": ("18202A", "18202A"), "focusRing": ("F4EFE2", "12171D"),
}

BANNED_CODENAME_TERMS = (
    "elder futhark", "rune cast", "runestone", "sandstorm", "arcane",
    "grimoire", "sorcery", "enchanted", "mystic", "alchemy", "mana pool",
)

HEX_OR_BLACK_RE = r"(?i)Color\.black|0xff[0-9a-f]{6}|#[0-9a-f]{6}"


def _read(path: Path, encoding: str = "utf-8") -> str:
    return path.read_text(encoding=encoding)


def check_balanced_delimiters(source: str, *, is_swift: bool = False) -> list[str]:
    """Verify balanced {}, (), [] while skipping comments and string literals."""
    stack: list[tuple[str, int]] = []
    matching = {"}": "{", ")": "(", "]": "["}
    i, n, line, block_depth = 0, len(source), 1, 0
    while i < n:
        ch, nxt = source[i], source[i + 1] if i + 1 < n else ""
        if ch == "\n":
            line += 1
            i += 1
            continue
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                i += 1
            continue
        if ch == "/" and nxt == "/":
            i = source.find("\n", i + 2)
            i = n if i < 0 else i
            continue
        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue
        if source[i : i + 3] == '"""':
            end = source.find('"""', i + 3)
            if end < 0:
                return [f"Line {line}: unterminated triple-quoted string"]
            line += source.count("\n", i + 3, end)
            i = end + 3
            continue
        if ch == '"':
            i += 1
            while i < n:
                sc = source[i]
                if sc == "\n":
                    line += 1
                    i += 1
                    break
                if sc == "\\":
                    if is_swift and i + 1 < n and source[i + 1] == "(":
                        i += 2
                        depth = 1
                        while i < n and depth > 0:
                            ic = source[i]
                            if ic == "\n":
                                line += 1
                            elif ic == '"':
                                i += 1
                                while i < n and source[i] != '"':
                                    i += 2 if source[i] == "\\" else 1
                            elif ic == "(":
                                depth += 1
                            elif ic == ")":
                                depth -= 1
                            i += 1
                        continue
                    i += 2
                    continue
                i += 1
                if sc == '"':
                    break
            continue
        if not is_swift and ch == "'":
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                    continue
                i += 1
                if source[i - 1] == "'":
                    break
            continue
        if ch in "{([":
            stack.append((ch, line))
        elif ch in "})]":
            if not stack or stack[-1][0] != matching[ch]:
                return [f"Line {line}: unexpected '{ch}' (open={stack[-1][0] if stack else 'none'})"]
            stack.pop()
        i += 1
    if block_depth > 0:
        return ["Unterminated block comment"]
    return [f"Line {open_line}: unclosed '{opener}'" for opener, open_line in stack]


class TestMobileV41StructureAndSyntax(unittest.TestCase):
    def test_required_ios_and_android_ui_files_exist(self) -> None:
        for path in IOS_REQUIRED_FILES + ANDROID_REQUIRED_FILES:
            self.assertTrue(path.is_file(), f"Missing: {path}")
            self.assertGreater(path.stat().st_size, 200, f"Empty: {path}")

    def test_balanced_syntax_delimiters_for_all_swift_and_kotlin_files(self) -> None:
        swift_files = sorted(IOS_DIR.rglob("*.swift"))
        kotlin_files = sorted(list(ANDROID_DIR.rglob("*.kt")) + list(ANDROID_DIR.rglob("*.kts")))
        self.assertGreaterEqual(len(swift_files), 7)
        self.assertGreaterEqual(len(kotlin_files), 7)
        for files, is_swift in ((swift_files, True), (kotlin_files, False)):
            for f in files:
                self.assertEqual(check_balanced_delimiters(_read(f), is_swift=is_swift), [], f"{f.relative_to(REPO)}")

    def test_ios_target_avoids_ios17_only_apis_and_inout_canvas_bugs(self) -> None:
        banned = (
            "@Bindable", ".symbolEffect(", ".contentTransition(.numericText",
            ".containerRelativeFrame(", ".scrollTargetLayout(", ".scrollPosition(",
            ".scrollTargetBehavior(", ".smooth(", ".snappy(", ".bouncy(",
            ".phaseAnimator(", ".keyframeAnimator(", ".visualEffect(", ".onChange(of:initial:",
            "@Observable", "ContentUnavailableView", ".sensoryFeedback", "inout GraphicsContext",
        )
        for sf in IOS_REQUIRED_FILES:
            src = _read(sf)
            for sym in banned:
                self.assertNotIn(sym, src, f"{sym} in {sf.name}")
            self.assertNotRegex(src, r"\.onChange\([^\n]*(?:initial:|\)\s*\{\s*\w+\s*,\s*\w+\s+in)")


class TestSilicaReticleDesignParity(unittest.TestCase):
    def _assert_all_in(self, src: str, tokens: tuple[str, ...], ctx: str = "") -> None:
        for tok in tokens:
            self.assertIn(tok, src, f"Missing {tok!r} in {ctx}")

    def test_shared_silica_hex_token_parity_between_ios_and_android(self) -> None:
        ios_theme = _read(IOS_UI_DIR / "SilicaTheme.swift")
        android_theme = _read(ANDROID_UI_DIR / "SilicaTheme.kt")
        self.assertEqual(len(PALETTE), 30)
        for idx, mode in enumerate(("dark", "light")):
            swift = ios_theme.split(f"static let {mode} = SilicaHexPalette(", 1)[1].split("\n    )", 1)[0]
            compose = android_theme.split(f"val {mode.title()}SilicaColors = SilicaColors(", 1)[1].split("\n)", 1)[0]
            for field, pair in PALETTE.items():
                name = re.sub("([A-Z])", r"_\1", field).upper()
                self._assert_all_in(ios_theme, (f"public let {field}Hex: String", f"{field}: Color {{ Color(silicaHex: hex.{field}Hex)"), "iOS theme")
                self.assertIn(f'{field}Hex: "#{pair[idx]}"', swift)
                self.assertIn(f'{mode.upper()}_{name} = "#{pair[idx]}"', android_theme)
                expected = f"{field} = Color(0xFF{pair[idx]})" if f"{field} = Color(" in compose else f"{field}: Color get() = if (isDark) Color(0xFF{pair[0]}) else Color(0xFF{pair[1]})"
                self.assertIn(expected, android_theme)
            for field in ("copper", "euvCyan", "roofOk", "fault", "gold", "line"):
                alpha = 0.12 if idx else (0.14 if field == "euvCyan" else 0.16)
                name = re.sub("([A-Z])", r"_\1", field).upper()
                self.assertIn(f"public let {field}SoftAlpha: Double", ios_theme)
                self.assertIn(f"{field}SoftAlpha: {alpha}", swift)
                self.assertIn(f"{mode.upper()}_{name}_SOFT_ALPHA = {alpha}f", android_theme)
        self.assertNotIn("SilicaHexPalette.dark.", ios_theme)

    def test_ceramic_plate_motion_and_instrument(self) -> None:
        for files in (IOS_REQUIRED_FILES, ANDROID_REQUIRED_FILES):
            wave, gauge = (_read(f) for f in files[1:3])
            self.assertNotRegex(wave + gauge, HEX_OR_BLACK_RE)
            self._assert_all_in(wave, ("dieBackground", "dieTextPrimary", "euvCyan", "5500", "abs(z)", "gu*gu + gv*gv", "Pause ", "Resume "), "wave")
            self._assert_all_in(gauge, ("270", "135", "accentCopper", "euvCyan", "clampedFullFraction"), "gauge")
        self._assert_all_in(_read(IOS_REQUIRED_FILES[1]), (".allowsHitTesting(isInteractive && !reduceMotion)", "guard isInteractive && !paused && !reduceMotion else { return }"), "iOS wave")
        self._assert_all_in(_read(ANDROID_REQUIRED_FILES[1]), ("LaunchedEffect(reduceMotion, isInteractive)", "if (reduceMotion || paused || !isInteractive) return@LaunchedEffect"), "Android wave")
        self.assertIn("0..<12", _read(IOS_REQUIRED_FILES[2]))
        self.assertIn("repeat(12)", _read(ANDROID_REQUIRED_FILES[2]))

    def test_gauge_spoken_summary_parity(self) -> None:
        swift = _read(IOS_REQUIRED_FILES[2]).split("public var accessibilitySummary:", 1)[1].split("#if", 1)[0]
        kotlin = _read(ANDROID_REQUIRED_FILES[2]).split("val accessibilitySummary:", 1)[1].split("fun build", 1)[0]
        expected = [
            "Memory roof %.1f percent.", "Memory roof unavailable.", "using",
            "%.1f gigabytes per second.", "Bandwidth unavailable.", "%.1f tokens per second.",
            "System-level cache assisted.", "Direct DRAM path.",
            "Floor 99.0 percent. Goal 99.9 percent.", "Thermal state",
        ]
        for source in (swift, kotlin):
            phrases = re.findall(r'"([^"]*)"', source)
            start = phrases.index(expected[0])
            self.assertEqual(phrases[start : start + len(expected)], expected)
            self.assertIn('deviceName, kernelName, "using", backend', source)
        self.assertIn('joined(separator: " ")', swift)
        self.assertIn('joinToString(" ")', kotlin)
        self.assertIn("thermalLevel.label", swift)
        self.assertIn("thermalCelsius", kotlin)

    def test_dictation_only_updates_the_draft(self) -> None:
        ios, android = _read(IOS_REQUIRED_FILES[-1]), _read(ANDROID_REQUIRED_FILES[-1])
        self._assert_all_in(ios, ("dictate($viewModel.promptDraft)", "sandruneDictation"), "iOS dictation")
        cb = android.split("LocalSpeechDictation(context) { value ->", 1)[1].split("}", 1)[0]
        self._assert_all_in(cb, ("draft = value", "onPromptChange(value.text)"), "Android dictation callback")
        self.assertNotIn("onSend", cb)

    def test_rune_paths_are_identical_and_chamfered(self) -> None:
        ios, android = _read(IOS_REQUIRED_FILES[-1]), _read(ANDROID_REQUIRED_FILES[-1])
        paths = ast.literal_eval(ios.split("static let paths: [[[Int]]] = ", 1)[1].split("\n    ]", 1)[0] + "]")
        kt_raw = android.split("private val runePaths = ", 1)[1].split("\n)", 1)[0] + ")"
        self.assertEqual(paths, ast.literal_eval(re.sub(r"(?:listOf|intArrayOf)\(", "[", kt_raw).replace(")", "]")))
        self.assertEqual(len(paths), 5)
        for rune in paths:
            for line in rune:
                self.assertEqual(len(line) % 2, 0)
                for i in range(2, len(line), 2):
                    dx, dy = abs(line[i] - line[i - 2]), abs(line[i + 1] - line[i - 1])
                    self.assertTrue(dx == dy or not dx or not dy)
        for app in (ios, android):
            self._assert_all_in(app, ('"Roof", "Chat", "Models", "Code", "Evolve"', "active =="), "nav")

    def test_trace_is_display_only_and_memory_is_segmented(self) -> None:
        for files in (IOS_REQUIRED_FILES, ANDROID_REQUIRED_FILES):
            app = _read(files[-1])
            marker = "private struct AgentOutput" if files is IOS_REQUIRED_FILES else "private fun AgentOutput"
            trace = app.split(marker, 1)[1].split("private fun sparkline", 1)[0]
            self._assert_all_in(trace, ("reasoningText", "expanded", "<THINKING TRACE>", " tok", "euvCyan", "text"), "trace")
            self.assertNotRegex(trace, r"\b(?:execute|eval|generate|sendPrompt)\(")
            self._assert_all_in(app, ("sr.roof(", "WaferCursor", "0x2800", "sparkline", "MemoryRail", "SandruneStreamSnapshot", "reasoningTokenCount", "StreamingOutput", "stream?.reasoningText", "stream?.text"), "app")
            self.assertRegex(app, r"(?:repeat\(16\)|ForEach\(0\.\.<16)")

    def test_dark_light_themes_and_tabular_numeric_typography(self) -> None:
        self._assert_all_in(_read(IOS_UI_DIR / "SilicaTheme.swift"), ("SilicaAppearance", "case dark", "case light", "ColorScheme", ".monospacedDigit()"), "iOS theme")
        self._assert_all_in(_read(ANDROID_UI_DIR / "SilicaTheme.kt"), ("SilicaThemeMode", "darkColorScheme", "lightColorScheme", "LocalSilicaColors", "CompositionLocalProvider", 'fontFeatureSettings = "tnum"', "FontFamily.Monospace"), "Android theme")

    def test_chladni_standing_wave_modes_and_reduced_motion_parity(self) -> None:
        ios_wave, android_wave = _read(IOS_UI_DIR / "ChladniWaveView.swift"), _read(ANDROID_UI_DIR / "ChladniWaveCanvas.kt")
        for m, n in ((2, 3), (3, 5), (4, 5), (3, 7)):
            self.assertIn(f"ChladniMode(m: {m}, n: {n})", ios_wave)
            self.assertIn(f"ChladniMode({m}, {n})", android_wave)
        for wave, app_path in ((ios_wave, IOS_REQUIRED_FILES[-1]), (android_wave, ANDROID_REQUIRED_FILES[-1])):
            app = _read(app_path)
            self._assert_all_in(wave, ("roofPct", "thinkingActive", "streamingActive", "voiceListening", "togglePause()", "frozenMode"), "wave")
            self._assert_all_in(app, ("roofPct", "thinkingActive", "streamingActive", "voiceListening"), "app")
            for bad in ("waveModeIndex", "cycle Chladni"):
                self.assertNotIn(bad, app)
        self._assert_all_in(ios_wave, (".task(id:", "Canvas {", "accessibilityReduceMotion", "onTapGesture", "staticPhase"), "iOS wave")
        self._assert_all_in(android_wave, ("Canvas(", "ANIMATOR_DURATION_SCALE", "isReducedMotionEnabled", "STATIC_PHASE", ".clickable", "HapticFeedbackType"), "Android wave")

    def test_silicon_roof_gauge_vernier_and_slc_honesty_parity(self) -> None:
        self._assert_all_in(_read(IOS_UI_DIR / "SiliconRoofGaugeView.swift"), ("floorPercent: Double = 99.0", "goalPercent: Double = 99.9", "vernierMinPercent: Double = 98.0", "vernierMaxPercent: Double = 100.0", "floor 99.0", "goal 99.9", '"DRAM"', '"*SLC"', "GB/s", "t/s", "thermalState"), "iOS gauge")
        self._assert_all_in(_read(ANDROID_UI_DIR / "SiliconRoofGauge.kt"), ("FLOOR_PERCENT: Float = 99.0f", "GOAL_PERCENT: Float = 99.9f", "VERNIER_MIN_PERCENT: Float = 98.0f", "VERNIER_MAX_PERCENT: Float = 100.0f", "floor 99.0", "goal 99.9", '"DRAM"', '"*SLC"', "GB/s", "t/s", "Vulkan 1.4", "NNAPI"), "Android gauge")

    def test_accessibility_haptics_and_edge_to_edge_navigation(self) -> None:
        ios_all = "\n".join(_read(p) for p in IOS_REQUIRED_FILES)
        and_all = "\n".join(_read(p) for p in ANDROID_REQUIRED_FILES)
        self._assert_all_in(ios_all, ("accessibilityLabel", "accessibilityHint", "accessibilityValue", "UISelectionFeedbackGenerator", "UIImpactFeedbackGenerator", "UINotificationFeedbackGenerator", "WaferRune", '"Chat"', '"Silicon"', '"Models"'), "iOS a11y")
        self._assert_all_in(and_all, ("contentDescription", "stateDescription", "WindowInsets.safeDrawing", "statusBarsPadding()", "navigationBarsPadding()", "imePadding()", "WaferDock", '"Chat"', '"Silicon"', '"Models"'), "Android a11y")

    def test_zero_corny_rune_or_sand_codenames_in_mobile_ui(self) -> None:
        for path in IOS_REQUIRED_FILES + ANDROID_REQUIRED_FILES:
            lower = _read(path).lower()
            for term in BANNED_CODENAME_TERMS:
                self.assertNotIn(term, lower, f"{term!r} in {path.relative_to(REPO)}")

    def test_android_offline_dictation_parity(self) -> None:
        app, ctrl = _read(ANDROID_UI_DIR / "SandruneMobileApp.kt"), _read(ANDROID_UI_DIR / "LocalSpeechDictation.kt")
        state, manifest = _read(ANDROID_UI_DIR / "SandruneMobileState.kt"), _read(ANDROID_DIR / "src/main/AndroidManifest.xml")
        self._assert_all_in(manifest, ("android.permission.RECORD_AUDIO", "android.speech.RecognitionService"), "manifest")
        self.assertEqual(app.count("permission.launch("), 1)
        self.assertIn("speech.start(draft) { permission.launch(", app)
        self._assert_all_in(ctrl, (
            "Build.VERSION.SDK_INT < 31", "isOnDeviceRecognitionAvailable(context)", "createOnDeviceSpeechRecognizer(context)",
            "EXTRA_PREFER_OFFLINE, true", "EXTRA_PARTIAL_RESULTS, true", "originalDraft = draft", "update(originalDraft)",
            "++generation", "old?.destroy()", "old?.cancel()", "abandonAudioFocusRequest", "change < 0",
            "if (final) finalizedSegments.add(text)", "if (final) interrupt()", "local.stopListening()",
            "handler.postDelayed(timeout, 3000L)", "handler.removeCallbacks", "ERROR_RECOGNIZER_BUSY",
            "ERROR_INSUFFICIENT_PERMISSIONS", "acceptSpeechResult(sessionId, activeSessionId, finalizeTimeout != null, final)",
            "runCatching { audio?.abandonAudioFocusRequest",
        ), "dictation controller")
        self._assert_all_in(state, ("sessionId == activeSessionId && (!finishing || final)", "finalizedSegments + activeInterim", "originalDraft + separator + tail"), "dictation state")
        self.assertLess(ctrl.index("activeSessionId = null"), ctrl.index("old?.cancel()"))
        self.assertLess(ctrl.index("focus = null"), ctrl.index("abandonAudioFocusRequest"))
        self._assert_all_in(app, ("ON_PAUSE -> speech.pause()", "ON_STOP -> speech.interrupt()", "onDispose", "if (value.text != draft.text) speech.interrupt()", "speech.cancel()", '"Stop" else "Mic"'), "app dictation")
        cancel, send = app.split('key("cancel")', 1)[1].split('key("send")', 1)
        self.assertIn("speech.cancel()", cancel)
        self.assertNotIn("onSend", cancel)
        self.assertIn("if (!speech.active) onSend()", send)
        self.assertNotIn("speech.cancel()", send)
        graceful = ctrl.split("fun stop()", 1)[1].split("fun interrupt(", 1)[0]
        self.assertIn("local.stopListening()", graceful)
        self.assertNotIn("activeSessionId = null", graceful)
        self.assertNotRegex(ctrl, r"createSpeechRecognizer|onSend|println|Log\.|java.io|https?:")

    def test_local_gguf_file_picker_parity_ios_and_android(self) -> None:
        self._assert_all_in(_read(IOS_UI_DIR / "SandruneMobileState.swift"), ("startAccessingSecurityScopedResource", "validateGGUFMagic", "sanitizeImportedFilename", "importLocalModel"), "iOS state")
        self._assert_all_in(_read(IOS_UI_DIR / "SandruneMobileAppView.swift"), (".fileImporter(", "UniformTypeIdentifiers", '"Import GGUF"'), "iOS app")
        self._assert_all_in(_read(ANDROID_UI_DIR / "SandruneMobileState.kt"), ("validateGgufMagic", "sanitizeImportedFilename", "importLocalModel", "sandrune_models"), "Android state")
        self._assert_all_in(_read(ANDROID_UI_DIR / "SandruneMobileApp.kt"), ("ActivityResultContracts.OpenDocument()", "rememberLauncherForActivityResult(", '"Import GGUF"'), "Android app")


class TestBridgePreservationProjectRefsAndHygiene(unittest.TestCase):
    def test_android_mesh_failure_logs_never_include_input_or_exception_text(self) -> None:
        checks = {
            ANDROID_UI_DIR.parent / "SandruneMeshClient.kt": (
                "probeNodeManifest resolve failed", "mesh token validation failed",
                "topology resolve failed", "topology JSON parse failed", "stream line JSON parse failed",
            ),
            ANDROID_UI_DIR / "SandruneMobileApp.kt": ("failed to restore saved mesh peers",),
            ANDROID_UI_DIR / "SandruneMobileState.kt": ("memory snapshot parse failed",),
        }
        for path, labels in checks.items():
            src = _read(path)
            for label in labels:
                lines = [ln.strip() for ln in src.splitlines() if f'System.err.println("[SandRunes] {label}' in ln]
                self.assertEqual(len(lines), 1, f"{path.name}: {label}")
                self.assertRegex(lines[0], r'^(?:\.onFailure \{ )?System\.err\.println\("\[SandRunes\] ' + re.escape(label) + r'(?:: \$\{(?:it|err)\.javaClass\.simpleName\})?"\)(?: \})?$')

    def test_ios_diagnostic_logs_never_include_raw_endpoints_paths_or_error_messages(self) -> None:
        pat = re.compile(r'^NSLog\("\[SandRunes\] [A-Za-z0-9 /_-]+(?: \((?:code=%ld|status=%d)\))?"(?:, \((?:error|err) as NSError\)\.code|, Int\(status\))?\)$')
        forbidden = ("%@", "localizedDescription", ".host", "canonicalHost", ".path", "peerID", "model.name")
        calls = [(p.name, i, ln.strip()) for p in sorted((IOS_DIR / "Sources").rglob("*.swift")) for i, ln in enumerate(_read(p).splitlines(), 1) if "NSLog(" in ln]
        self.assertGreaterEqual(len(calls), 27)
        for name, lineno, stmt in calls:
            for bad in forbidden:
                self.assertNotIn(bad, stmt, f"{name}:{lineno}")
            self.assertRegex(stmt, pat, f"{name}:{lineno}")

    def test_bridge_apis_preserved_and_bound_cleanly(self) -> None:
        pairs = (
            (IOS_DIR / "Sources/SandruneKit/SandruneEngine.swift", ("public actor SandruneEngine", "public func load(", "public func generate(", "public func availableMemoryBytes() async -> UInt64", "public func memoryBudget(", "public func unload()")),
            (IOS_UI_DIR / "SandruneMobileState.swift", ("engine.load(", "engine.generate(", "engine.availableMemoryBytes()", "engine.unload()")),
            (ANDROID_DIR / "kotlin/tech/kyanitelabs/sandrune/SandruneEngine.kt", ("class SandruneEngine", "fun open(", "fun generate(", "fun getMemoryInfo(): String", "fun queryMemoryInfo(): String", "override fun close()")),
            (ANDROID_UI_DIR / "SandruneMobileState.kt", ("SandruneEngine.open(", "engine.generate(", "SandruneEngine.queryMemoryInfo()", ".close()")),
        )
        for path, toks in pairs:
            src = _read(path)
            for tok in toks:
                self.assertIn(tok, src, f"{path.name}: {tok}")

    def test_package_gradle_and_manifest_references_resolve(self) -> None:
        pkg = _read(IOS_DIR / "Package.swift")
        for rel in ("Sources/SandruneKit", "Tests/SandruneKitTests"):
            self.assertIn(f'path: "{rel}"', pkg)
            self.assertTrue((IOS_DIR / rel).is_dir())
        gradle = _read(ANDROID_DIR / "build.gradle.kts")
        for tok in ('namespace = "tech.kyanitelabs.sandrune"', "compose = true", 'id("org.jetbrains.kotlin.plugin.compose")', "androidx.compose:compose-bom:", "androidx.compose.material3:material3", 'manifest.srcFile("src/main/AndroidManifest.xml")', 'kotlin.srcDirs("kotlin")', 'path = file("CMakeLists.txt")'):
            self.assertIn(tok, gradle)
        self.assertTrue((ANDROID_DIR / "kotlin").is_dir())
        self.assertTrue((ANDROID_DIR / "CMakeLists.txt").is_file())
        self.assertEqual(ET.parse(ANDROID_DIR / "src/main/AndroidManifest.xml").getroot().tag, "manifest")

    def test_strict_ascii_and_zero_law4_leaks_across_mobile_tree(self) -> None:
        leak_pat = re.compile(r"(?:/home/|/Users/|\bWave\s+[0-9]+[A-Z]?\b)", re.IGNORECASE)
        skip_dirs = {"build", ".cxx", ".gradle", ".build", "__pycache__", ".swiftpm", ".git"}
        exts = {".swift", ".kt", ".kts", ".xml", ".py", ".md", ".properties", ".sh", ".h", ".hpp", ".c", ".cc", ".cpp", ".m", ".mm", ".modulemap", ".plist", ".xcprivacy", ".txt", ".json", ".yml", ".yaml"}
        names = {"CMakeLists.txt", ".gitignore", ".gitattributes"}
        checked = 0
        for path in sorted(MOBILE_DIR.rglob("*")):
            if not path.is_file() or (set(path.relative_to(MOBILE_DIR).parts[:-1]) & skip_dirs):
                continue
            if path.suffix.lower() not in exts and path.name not in names:
                continue
            raw = path.read_bytes()
            self.assertEqual(sum(1 for b in raw if b >= 128), 0, f"Non-ASCII in {path.relative_to(REPO)}")
            if path.resolve() != Path(__file__).resolve():
                self.assertIsNone(leak_pat.search(raw.decode("utf-8")), f"Leak in {path.relative_to(REPO)}")
            checked += 1
        self.assertGreaterEqual(checked, 20)

    def test_tablet_ipad_adaptive_command_deck_parity(self) -> None:
        ios_app, ios_gauge, ios_wave = (_read(IOS_UI_DIR / n) for n in ("SandruneMobileAppView.swift", "SiliconRoofGaugeView.swift", "ChladniWaveView.swift"))
        and_app, and_gauge, and_wave = (_read(ANDROID_UI_DIR / n) for n in ("SandruneMobileApp.kt", "SiliconRoofGauge.kt", "ChladniWaveCanvas.kt"))
        for tok in ("tabletLayoutMinWidth: CGFloat = 720", "phoneLandscapeMaxHeight: CGFloat = 520", "useTwoPane", "isLandscapeTablet", "isCompactHeight", "AnyLayout(HStackLayout(spacing: 0))", "waferNavRail", "wideCommandHeader", "chatSiliconSidecar", "hardwareTelemetryStrip", "SilicaMonolithStrip", "editorialAnalysisCard", "LIVE SILICON TELEMETRY", "LOCAL MODEL SWITCHER", "CODE MODE / LOCAL ROOF RECEIPTS", "EVOLVE / LOCAL THROUGHPUT HISTORY", "0-based scale", "LIVE STREAM & TRACE MONITOR", "viewport: viewport", "SilicaNavBarVisibilityModifier"):
            self.assertIn(tok, ios_app)
        self.assertNotIn("userInterfaceIdiom", ios_app)
        for tok in ("BoxWithConstraints", "widthDp >= 720f", "useTwoPane", "isLandscapeTablet", "isCompactHeight", "movableContentOf<", "rememberSaveable", "WaferNavRail", "WideCommandHeader", "HardwareTelemetryStrip", "SilicaMonolithStrip", "LIVE SILICON TELEMETRY", "LOCAL MODEL SWITCHER", "CODE MODE / LOCAL ROOF RECEIPTS", "EVOLVE / LOCAL THROUGHPUT HISTORY", "0-based scale", "LIVE STREAM & TRACE MONITOR", "viewport = vp", "horizontalScroll(rememberScrollState())"):
            self.assertIn(tok, and_app)
        for neutral in ("background", "surface", "surfaceHi", "surfaceWell", "borderHairline", "lineStrong"):
            hx = PALETTE[neutral][0]
            r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
            self.assertTrue(r <= g <= b, f"{neutral} #{hx}")
        for bad, src in ((".task(id: mode)", ios_wave), (".frame(height: 48)", ios_wave), ("remember(activeMode)", and_wave), (".height(48.dp)", and_wave)):
            self.assertNotIn(bad, src)
        for tok in ("RoofArcShape", "reduceMotion ? nil : .spring", "busStartX:", "drawDune", "stageHeight", "360", "184", "ViewThatFits"):
            self.assertIn(tok, ios_gauge)
        for tok in ("animateFloatAsState", "if (reduceMotion) snap() else spring", "usableW", "drawDune", "stageHeight", "360", "184", "maxWidth >= 520.dp"):
            self.assertIn(tok, and_gauge)
        for src in (ios_wave, and_wave):
            self.assertIn("energy", src)
            self.assertIn("minorStep", src)
        self.assertIn("rememberSaveable", and_wave)
        kt_styles = set(re.findall(r"\bval\s+([A-Za-z0-9_]+)\s*=\s*TextStyle\(", _read(ANDROID_UI_DIR / "SilicaTheme.kt")))
        sw_styles = set(re.findall(r"\bpublic\s+static\s+let\s+([A-Za-z0-9_]+)\s*=\s*Font\.", _read(IOS_UI_DIR / "SilicaTheme.swift")))
        for src in (and_app, and_gauge, and_wave):
            for used in re.findall(r"\bSilicaTextStyles\.([A-Za-z0-9_]+)", src):
                self.assertIn(used, kt_styles)
        for src in (ios_app, ios_gauge, ios_wave):
            for used in re.findall(r"\bSilicaTypography\.([A-Za-z0-9_]+)", src):
                self.assertIn(used, sw_styles)
        for src in (ios_app, ios_gauge, ios_wave, and_app, and_gauge, and_wave):
            self.assertNotRegex(src, HEX_OR_BLACK_RE)

    def test_ascii_frame_and_background_parity(self) -> None:
        ios_theme, ios_app = _read(IOS_UI_DIR / "SilicaTheme.swift", "ascii"), _read(IOS_UI_DIR / "SandruneMobileAppView.swift", "ascii")
        and_theme, and_app = _read(ANDROID_UI_DIR / "SilicaTheme.kt", "ascii"), _read(ANDROID_UI_DIR / "SandruneMobileApp.kt", "ascii")
        for sym in ("SilicaAsciiBackground", "SilicaAsciiHeaderRail", "SilicaAsciiCornerOverlay"):
            self.assertIn(sym, ios_theme)
        for sym in ("SilicaAsciiBackground()", "SilicaAsciiHeaderRail("):
            self.assertIn(sym, ios_app)
        for bad in (".background(theme.background)", ".background(theme.background.ignoresSafeArea())"):
            self.assertNotIn(bad, ios_app)
        for sym in ("fun SilicaAsciiBackground(", "fun SilicaAsciiHeaderRail(", "fun Modifier.silicaAsciiFrame(", ".clearAndSetSemantics {}"):
            self.assertIn(sym, and_theme)
        for sym in ("SilicaAsciiBackground(", 'SilicaAsciiHeaderRail(title = "Live Stream", rightTag = "SSE")', 'SilicaAsciiHeaderRail(title = "Active Model", rightTag = "GGUF")', ".silicaAsciiFrame(", "containerColor = Color.Transparent"):
            self.assertIn(sym, and_app)

    def test_mobile_mesh_security_contracts(self) -> None:
        ios_mesh = _read(IOS_DIR / "Sources/SandruneKit/Mesh/SandruneMesh.swift", "ascii")
        and_mesh = _read(ANDROID_DIR / "kotlin/tech/kyanitelabs/sandrune/SandruneMeshClient.kt", "ascii")
        non_comment_ios = "\n".join(ln for ln in ios_mesh.splitlines() if not ln.strip().startswith("//"))
        for bad in ("bytes.lines", "session.data(for:"):
            self.assertNotIn(bad, non_comment_ios)
        for tok in ('canon.hasSuffix(".ts.net") && checked.transport != .tailnet', 'canon.hasSuffix(".local") && checked.transport != .lan', "classified.transport == .lan", "maxSSELineBytes = 65_536", "maxSSETotalBytes = 4 * 1024 * 1024", "maxProbeBytes = 262_144", "DispatchWorkItem", "case .waiting(let err):", "case .cancelled:", ".prefix(128)", "DecodingError.dataCorruptedError", "cfg.httpShouldSetCookies = false", "sanitizeBearerToken(", "Self.scanSSEChunk(respBody,", "(segment.last == 0x0D) ? Data(segment.dropLast()) : Data(segment)", "let hasTrailingCR = segment.isEmpty ? (lineBuffer.last == 0x0D) : (segment.last == 0x0D)", "(lineBuffer.last == 0x0D) ? lineBuffer.count - 1 : lineBuffer.count", "withTaskCancellationHandler", "PinnedHTTPSRequestController", "if !done { try await Self.flushSSETail(&lineBuffer,", "if ((lineBuffer.last == 0x0D) ? lineBuffer.count - 1 : lineBuffer.count) > maxSSELineBytes {"):
            self.assertIn(tok, ios_mesh, tok)
        send_block = ios_mesh.split("PinnedHTTPSRequestController", 1)[1].split("conn.send(content: request, completion: .contentProcessed {", 1)[1].split("})", 1)[0]
        self.assertIn("self.finishLocked(.failure(err))", send_block)
        self.assertIn("self.receiveMoreLocked()", send_block)
        self.assertNotIn("BufferedReader", and_mesh)
        for tok in ("vTransport == MeshTransport.TAILNET", "vTransport == MeshTransport.LAN", "if (transport != MeshTransport.LAN) return", "class BoundedInputStream", "fun readBoundedLine(", "ThreadPoolExecutor(", "probeExecutor.execute"):
            self.assertIn(tok, and_mesh, tok)
        bounded = and_mesh.split("private fun readBoundedLine(", 1)[1].split("fun startLanDiscovery(", 1)[0]
        self.assertEqual(bounded.count('throw IllegalStateException("SSE line exceeded safety cap")'), 3)
        self.assertIn("if (sb.length > maxChars + 1 || (sb.length == maxChars + 1 && ch != '\\r'.code)) {", bounded)
        self.assertNotIn("sb.length >= maxChars", bounded)
        self.assertLess(bounded.index("if (ch < 0)"), bounded.index("if (ch == '\\n'.code)"))
        self.assertLess(bounded.index("if (ch == '\\n'.code)"), bounded.index("sb.append(ch.toChar())"))
        self.assertIn("if (sb.length > maxChars) {", bounded.split("if (ch < 0) {", 1)[1].split("sawAny = true", 1)[0])
        lan = and_mesh.split("fun startLanDiscovery(", 1)[1].split("fun stopLanDiscovery(", 1)[0]
        self.assertEqual(lan.count("val sessionGen = discoveryGeneration.incrementAndGet()"), 1)
        self.assertNotIn("val gen = discoveryGeneration.get()", lan)
        self.assertNotIn("discoveryGeneration.get() != gen", lan)
        self.assertGreaterEqual(lan.count("discoveryGeneration.get() != sessionGen"), 7)
        self.assertEqual(lan.count("if (discoveryGeneration.get() == sessionGen) stopLanDiscovery()"), 4)

    def test_mobile_v62_semantic_roles_and_documents_engram_contract(self) -> None:
        ios_theme, ios_app, ios_state, ios_gauge, ios_wave, ios_dev = (_read(IOS_UI_DIR / n, "ascii") for n in ("SilicaTheme.swift", "SandruneMobileAppView.swift", "SandruneMobileState.swift", "SiliconRoofGaugeView.swift", "ChladniWaveView.swift", "SandruneDeviceView.swift"))
        and_theme, and_app, and_state, and_gauge, and_wave = (_read(ANDROID_UI_DIR / n, "ascii") for n in ("SilicaTheme.kt", "SandruneMobileApp.kt", "SandruneMobileState.kt", "SiliconRoofGauge.kt", "ChladniWaveCanvas.kt"))
        for bad, src in ((".tint(theme.accentCopper)", ios_app), ("Silica Reticle v6.0", ios_app), ("Silica Reticle v6.0", and_app), ("Form {", ios_app), (".foregroundColor(.red)", ios_app), (".foregroundColor(.secondary)", ios_app), ("TimelineView(", ios_theme), ("while (true)", and_theme), ("while !Task.isCancelled", ios_wave), ("while (true)", and_wave), ("primary = silicaColors.accentCopper", and_theme), ("theme.duneOchre.opacity(0.45)", ios_gauge), ("colors.duneOchre.copy(alpha = 0.45f)", and_gauge)):
            self.assertNotIn(bad, src)
        for tok, src in ((".tint(theme.euvCyan)", ios_app), ("primary = silicaColors.euvCyan", and_theme), ("SandruneBrandMark", ios_app), ("userDocumentsDirectory", ios_state), ("resolveSiblingEngram", ios_state), ("engine.loadExplicit(files, originalURL: url", ios_state), ("phase == .active", ios_dev), (".refreshable", ios_app), ("refreshModels()", ios_app), ("DIRECTORY_DOWNLOADS", and_state), ("DIRECTORY_DOCUMENTS", and_state), ("resolveSiblingEngram", and_state), ("engramPath = null", and_app), ("controller.loadExplicitModel(files, File(path), identity", and_app), ("Lifecycle.Event.ON_RESUME", and_app), ("FITS_IN_VRAM_ZERO_SWAP", ios_state), ("FITS_IN_VRAM_ZERO_SWAP", and_state), ("evaluateFleetPlan", ios_state), ("evaluateMobileFleetPlan", and_state)):
            self.assertIn(tok, src)
        for tok in ("02C // ZERO-SWAP ENVELOPE", "03B // FLEET PLANNER & FAILOVER DRILL", "TP >=40G:"):
            self.assertIn(tok, ios_app)
            self.assertIn(tok, and_app)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    unittest.main()
