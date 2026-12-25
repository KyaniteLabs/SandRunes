#!/usr/bin/env python3
"""Unit and integration tests for SandRunes v4.1 TUI and opt-in Web GUI."""

from __future__ import annotations

import ast
import importlib.machinery
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    if spec is None:
        raise RuntimeError(f"Failed to load spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    loader.exec_module(mod)
    return mod


sandrune_cli = _load_script_module("sandrune_cli_ui_test", TOOLS_DIR / "sandrune")
sandrune_tui = _load_script_module("sandrune_tui_v41_test", TOOLS_DIR / "sandrune-tui")
ui_server = _load_script_module("sandrune_ui_server_test", TOOLS_DIR / "ui_server.py")


class _FakeCursesWindow:
    """Minimal curses window stub enforcing strict bounds & bottom-right guard."""

    def __init__(self, height: int, width: int, keys: list[int] | None = None) -> None:
        self.height = height
        self.width = width
        self.keys = list(keys or [])
        self.writes: list[tuple[int, int, str]] = []
        self.bottom_right_violations = 0
        self.oob_violations = 0

    def getmaxyx(self) -> tuple[int, int]:
        return (self.height, self.width)

    def erase(self) -> None:
        self.writes.clear()

    def refresh(self) -> None:
        return

    def keypad(self, flag: bool) -> None:
        return

    def timeout(self, ms: int) -> None:
        return

    def getch(self) -> int:
        if self.keys:
            return self.keys.pop(0)
        return ord("q")

    def addstr(self, y: int, x: int, text: str, attr: int = 0) -> None:
        if y < 0 or y >= self.height or x < 0 or x >= self.width:
            self.oob_violations += 1
            raise sandrune_tui.curses.error("out of bounds")
        if x + len(text) > self.width:
            self.oob_violations += 1
            raise sandrune_tui.curses.error("wrapped past right edge")
        if y == self.height - 1 and (x + len(text)) >= self.width:
            self.bottom_right_violations += 1
            raise sandrune_tui.curses.error("bottom-right cell write")
        self.writes.append((y, x, text))


class TestProductionHygiene(unittest.TestCase):
    def test_zero_bare_asserts_in_production_python(self) -> None:
        prod_files = [
            TOOLS_DIR / "sandrune",
            TOOLS_DIR / "sandrune-tui",
            TOOLS_DIR / "ui_server.py",
        ]
        for path in prod_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
            self.assertEqual(
                asserts,
                [],
                f"Bare assert statement(s) found in {path.name} at lines {asserts}",
            )

    def test_ui_bundle_size_and_no_external_cdn(self) -> None:
        html_path = TOOLS_DIR / "ui_assets" / "index.html"
        self.assertTrue(html_path.is_file(), "ui_assets/index.html must exist")
        raw = html_path.read_bytes()
        self.assertGreater(len(raw), 4096)
        self.assertLess(len(raw), 150 * 1024, "index.html must be < 150 KB")
        self.assertLess(len(raw), ui_server.UI_MAX_BUNDLE_BYTES, "index.html must be < 280 KB")

        text = raw.decode("ascii")
        self.assertNotIn("data-mode=", text)
        # No external script/stylesheet/font CDNs
        self.assertIsNone(re.search(r"<script[^>]+src=", text, re.IGNORECASE))
        self.assertIsNone(re.search(r"<link[^>]+href=[\"']https?://", text, re.IGNORECASE))
        self.assertNotIn("googleapis.com", text)
        self.assertNotIn("jsdelivr.net", text)
        self.assertNotIn("unpkg.com", text)
        self.assertNotIn("/home/", text)

        # Required v6 desktop features
        for token in (
            "Silicon & Mesh",
            "Models",
            "Fleet",
            "Evolve",
            "Auto Code Mode",
            "/api/status",
            "/api/models",
            "/api/fleet",
            "/api/evolve",
            "98\\u2013100%",
            "floor 99.0",
            "goal 99.9",
            "data-theme",
            "clipboard",
            "data-silicon",
        ):
            self.assertIn(token, text, f"Missing expected v6 GUI marker: {token}")
        self.assertGreaterEqual(text.count("referrerPolicy:'same-origin'"), 3)


    def test_web_theme_contract(self) -> None:
        spec = (TOOLS_DIR.parents[1] / "DESIGN-SYSTEM.md").read_text()
        html = (TOOLS_DIR / "ui_assets/index.html").read_text(encoding="ascii")
        for theme in ("dark", "light"):
            def declarations(source):
                block = source.split(f':root[data-theme="{theme}"] {{', 1)[1].split("}", 1)[0]
                pairs = re.findall(r"(--[\w-]+):\s*([^;]+);", block)
                self.assertEqual(len(pairs), 36)
                self.assertEqual(len(dict(pairs)), 36)
                self.assertEqual(sum(value.startswith("#") for _, value in pairs), 24)
                self.assertEqual(sum(value.startswith("rgba(") for _, value in pairs), 6)
                return dict(pairs)

            tokens = declarations(spec)
            self.assertEqual(declarations(html), tokens)
            for name in tokens:
                self.assertIn(f"var({name})", html)

    def test_waybar_stock_and_warning_styles(self) -> None:
        css = (TOOLS_DIR / "omarchy/waybar-sandrune.css").read_text(encoding="ascii")
        rules = dict(re.findall(r"^#custom-sandrune([\w.:]*)\s*\{([^}]+)\}", css, re.M))
        self.assertIn("@foreground", rules[""])
        self.assertIn("border-left-color: @sr_silica", rules[""])
        self.assertIn("color: @sr_warn_ink", rules[".warn"])
        self.assertIn("background-color: mix(@background, #F26B7A", rules[".warn"])
        self.assertIn("background-color:", rules[":hover"])
        self.assertIn("background-color:", rules[".warn:hover"])

    def test_live_chat_reduced_motion_navigation_and_focus(self) -> None:
        chrome = shutil.which("chromium") or shutil.which("google-chrome")
        if not chrome:
            self.skipTest("Chromium required for browser streams")
        html = (TOOLS_DIR / "ui_assets/index.html").read_text(encoding="ascii")
        # Keep the real page, click handlers, stream reader and render cycle.
        # Deliver frames manually so intermediate text is checked before EOF.
        checks = r"""
;(async()=>{
 const check=(ok,label)=>{if(!ok)throw Error(label)}
 const click=sel=>$(sel).click()
 const unique=()=>{
  const ids=$$('button,textarea,input,select,summary').map(el=>el.dataset.focusId)
  check(ids.every(Boolean)&&new Set(ids).size===ids.length,'focus ids '+ids.join(','))
 }
 const streams=[]
 window.fetch=async(url,opts)=>{
  if(url!=='/api/chat/stream')return new Response('{"data":[]}')
  check(opts.mode==='same-origin'&&opts.referrerPolicy==='same-origin'&&opts.redirect==='error','fetch policy')
  return new Response(new ReadableStream({start(c){streams.push({c,signal:opts.signal})}}))
 }
 const flush=()=>new Promise(resolve=>setTimeout(resolve,0))
 const write=async(index,str)=>{
  streams[index].c.enqueue(new TextEncoder().encode(str))
  await flush()
 }
 check(motion.matches,'reduced motion')
 unique()
 state.cmSession='test'
 click('[data-ws="runner"]')
 for(const mode of ['exec']){
  click('[data-cm-mode="'+mode+'"]')
  unique()
  const reset=$('[data-action="cm-reset"]')
  reset.focus()
  paint()
  check(document.activeElement.dataset.focusId===mode+'-reset','reset '+mode)
 }
 click('[data-cm-mode="prompt"]')
 unique()
 const prompt=$('[data-runner="prompt"]')
 prompt.focus()
 prompt.value='hello'
 prompt.dispatchEvent(new Event('input',{bubbles:true}))
 prompt.setSelectionRange(1,3)
 paint()
 check(document.activeElement.dataset.focusId==='runner-prompt'&&document.activeElement.selectionEnd===3,'caret')
 const send=()=>click('[data-action="send-prompt"]')
 send()
 await write(0,': comment\r\n\r\ndata: broken\r\n\r\ndata: {"reasoning_content":\r\n')
 await write(0,': ping\r\ndata: "plan"}\r\n\r')
 await write(0,'\n')
 check(!$('[data-thinking]').hidden&&$('#webThinkTxt').textContent==='plan','thinking')
 check($('#webThinkMeta').textContent.includes('tok')&&$('#webStreamStat').textContent.startsWith('Thinking'),'trace stats')
 await write(0,'data: {"done":true}\n\n')
 check(!state.runnerBusy&&state.runnerOutput==='','thinking only')
 send()
 await write(1,'data:{"content":"answer"}\n\n')
 check($('#webAnsTxt').textContent==='answer'&&$('[data-thinking]').hidden,'answer only')
 check($('#webStreamStat').textContent.startsWith('Answering'),'live status')
 click('[data-ws="overview"]')
 click('[data-ws="runner"]')
 send()
 await write(2,'data: {"content":"fresh"}\n\n')
 await write(1,'data: {"content":"stale","done":true}\n\n')
 check(streams[1].signal.aborted&&state.runnerBusy&&$('#webAnsTxt').textContent==='fresh','stale stream')
 await write(2,'data: {"done":true}\n\n')
 check(!state.runnerBusy&&$('#webStreamStat').textContent.startsWith('Complete'),'complete')
 document.body.dataset.chatResult='pass'
})().catch(err=>document.body.dataset.chatResult=String(err))
"""
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "chat.html"
            page.write_text(html.replace("\nsyncAll()\n})()", "\nsyncAll()\n" + checks + "\n})()"))
            result = subprocess.run(
                [chrome, "--headless", "--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu",
                 "--disable-background-networking", "--force-prefers-reduced-motion",
                 "--virtual-time-budget=3000", f"--user-data-dir={tmp}/profile", "--dump-dom", page.as_uri()],
                capture_output=True, text=True, timeout=60, check=True,
            )
            match = re.search(r'data-chat-result="([^"]*)"', result.stdout)
            self.assertIsNotNone(match, result.stderr[-500:])
            self.assertEqual(match.group(1), "pass")

    def test_light_canvases_pause_resume_and_editor_escape(self) -> None:
        chrome = shutil.which("chromium") or shutil.which("google-chrome")
        if not chrome:
            self.skipTest("Chromium is required for the browser interaction test")
        html = (TOOLS_DIR / "ui_assets/index.html").read_text(encoding="ascii")
        # Control the frame clock so the test can inspect pause without a timing race.
        setup = """
        <script>
        const frames = new Map()
        let nextId = 0
        window.requestAnimationFrame = fn => { frames.set(++nextId, fn); return nextId }
        window.cancelAnimationFrame = id => frames.delete(id)
        localStorage.setItem('sandrune_theme','dark')
        </script>
        """
        checks = """
        <script>
        const find = selector => document.querySelector(selector)
        find('[data-action="theme"]').click()
        const checks = [document.documentElement.dataset.theme === 'light']
        for (const id of ['heroCanvas','dunePixel','sprAgx','sprDune','sprRune']) {
          const cv = document.getElementById(id)
          const pixels = cv.getContext('2d').getImageData(0,0,cv.width,cv.height).data
          let dark = 0
          for (let i=0; i<pixels.length; i+=4)
            if (Math.max(pixels[i],pixels[i+1],pixels[i+2]) < 50) dark++
          checks.push(dark <= cv.width*cv.height*0.01)
        }
        const bounds = find('#btnPause').getBoundingClientRect()
        checks.push(bounds.width >= 44 && bounds.height >= 44)
        const mode = pair => find('#heroCanvas').getAttribute('aria-label').endsWith(pair)
        checks.push(mode('2,3'))
        find('#btnPause').click()
        checks.push(frames.size === 0 && find('#btnPause').textContent === 'Resume')
        find('#btnPause').click()
        checks.push(frames.size === 1 && find('#btnPause').textContent === 'Pause')
        find('[data-ws="runner"]').click()
        find('[data-cm-mode="exec"]').click()
        const editor = find('[data-cm="code"]')
        const press = key => editor.dispatchEvent(new KeyboardEvent('keydown',{key,bubbles:true,cancelable:true}))
        checks.push(!press('Tab'), press('Escape'), press('Tab'))
        find('[data-cm-mode="prompt"]').click()
        checks.push(!!find('#chatPlate'), !!find('[data-action="mic"]'))
        document.body.dataset.results = JSON.stringify(checks)
        </script>
        """
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "test.html"
            page.write_text(html.replace("<script>", setup + "<script>", 1).replace("</body>", checks + "</body>"))
            result = subprocess.run(
                [chrome, "--headless", "--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu",
                 "--disable-background-networking", "--virtual-time-budget=3000",
                 f"--user-data-dir={tmp}/profile", "--dump-dom", page.as_uri()],
                capture_output=True, text=True, timeout=60, check=True,
            )
            match = re.search(r'data-results="(\[.*?\])"', result.stdout)
            self.assertIsNotNone(match, result.stderr[-500:])
            self.assertEqual(json.loads(match.group(1)), [True] * 15)


class TestBrailleWaveAndTUI(unittest.TestCase):
    def test_braille_wave_all_four_modes_exact_unicode_and_distinct(self) -> None:
        outputs = []
        for mode_idx in range(4):
            lines = sandrune_tui.render_braille_wave(cols=36, rows=4, mode_idx=mode_idx, phase=0.65, pct=99.7)
            self.assertEqual(len(lines), 4)
            for ln in lines:
                self.assertEqual(len(ln), 36)
                for ch in ln:
                    cp = ord(ch)
                    self.assertGreaterEqual(cp, 0x2800)
                    self.assertLessEqual(cp, 0x28FF)
            joined = "\n".join(lines)
            # Must draw active dots, not blank canvas
            self.assertTrue(any(ord(ch) > 0x2800 for ch in joined))
            outputs.append(joined)
        self.assertEqual(len(set(outputs)), 4, "All 4 Chladni modes must produce distinct patterns")

    def test_braille_wave_evolve_climb_with_and_without_history(self) -> None:
        empty_lines = sandrune_tui.render_braille_wave(cols=30, rows=4, kind="evolve", history=None, candidate=None)
        self.assertEqual(len(empty_lines), 4)
        self.assertTrue(all(len(ln) == 30 for ln in empty_lines))
        # Floor & goal ticks still present even with empty history
        self.assertTrue(any(ord(ch) > 0x2800 for ln in empty_lines for ch in ln))

        hist_lines = sandrune_tui.render_braille_wave(
            cols=30,
            rows=4,
            kind="evolve",
            history=[98.2, 98.7, 99.1, 99.5, 99.7],
            candidate=99.8,
        )
        self.assertEqual(len(hist_lines), 4)
        self.assertNotEqual("\n".join(empty_lines), "\n".join(hist_lines))

    def test_braille_bar_and_vernier_line(self) -> None:
        self.assertEqual(sandrune_tui.braille_bar(0.0, 10), "\u2800" * 10)
        self.assertEqual(sandrune_tui.braille_bar(100.0, 10), "\u28ff" * 10)
        half = sandrune_tui.braille_bar(25.0, 10)
        self.assertEqual(len(half), 10)
        self.assertTrue(all(0x2800 <= ord(c) <= 0x28FF for c in half))

        vern = sandrune_tui.render_vernier_line(40, 99.7)
        self.assertEqual(len(vern), 40)
        self.assertIn("\u2502", vern)
        self.assertIn("\u2503", vern)
        self.assertIn("\u25c6", vern)

    def _sample_snapshot(self, evolve_summary=None) -> object:
        mem = sandrune_tui.MemInfo(total_gib=24.0, available_gib=16.5, swap_total_gib=4.0, swap_free_gib=3.5)
        th = sandrune_tui.ThermalInfo(ac_online=True, system_w=18.2, heatpipe_w=6.4, fan_rpms=[2100])
        vk = sandrune_tui.VulkanInfo(
            device="Apple M1 Pro (Honeykrisp)",
            driver="Mesa 27.0 Honeykrisp",
            api="1.4.303",
            subgroup_size=32,
            coopmat_live=True,
            push_descriptor=True,
            coopmat_status="ACTIVE",
            peak_bw_gbs=168.6,
        )
        models = [
            sandrune_tui.ModelEntry(
                path=Path("/tmp/Qwen3-4B-Q4_K_M.gguf"),
                display_name="Qwen3-4B-Q4_K_M.gguf",
                size_bytes=int(2.3 * (1024 ** 3)),
                tag="FITS_CLEAN",
            )
        ]
        ev = evolve_summary if evolve_summary is not None else sandrune_tui.EvolveSummary()
        fleet = sandrune_tui.build_fleet_records(vk, ev)
        return sandrune_tui.Snapshot(
            timestamp=1734367000.0,
            mem=mem,
            thermal=th,
            vulkan=vk,
            units=[],
            models=models,
            model_dirs=[Path("/tmp")],
            sandrune_cli=None,
            evolve=ev,
            fleet=fleet,
        )

    def test_render_once_all_views_and_widths(self) -> None:
        snap = self._sample_snapshot()
        for view in ("overview", "models", "fleet", "evolve"):
            for width in (50, 80, 108):
                out = sandrune_tui.render_once(snap, use_color=False, view=view, width=width)
                self.assertIn("SANDRUNES", out)
                self.assertIn("Ove" if width < 80 else "Overview", out)
                if view == "overview":
                    self.assertIn("MODE (3,7)", out)
                    self.assertIn("Floor 99.0%", out)
                    self.assertIn("Goal 99.9%", out)
                    self.assertIn("16.50 / 24.00 GiB avail", out)
                elif view == "fleet":
                    self.assertIn("*SLC", out)
                    self.assertIn("DRAM", out)
                elif view == "evolve":
                    self.assertIn("No live evolution receipts found yet", out)

    def test_evolve_receipt_reader_live_and_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty = sandrune_tui.collect_evolve_summary(cache_dir=root / "c_empty", evolve_dir=root / "e_empty")
            self.assertFalse(empty.has_runs)
            self.assertEqual(empty.receipt_count, 0)

            cdir = root / "cache"
            cdir.mkdir(parents=True)
            receipt = {
                "device": "Steam Deck RDNA2",
                "best_roof_pct": 99.7,
                "climb_history": [98.4, 98.9, 99.2, 99.5, 99.7],
                "corpus_summary": {"total_candidates": 42, "eligible_total": 35, "failing_total": 7},
                "test_backend_ops_correctness": {"total_passed": 512, "total_failed": 0},
                "test_backend_ops_perf_abba": [
                    {"regime": "rdna2|mul_mat_vec|f16|4096x1x4096", "e2e_abba_speedup_pct": 14.2, "roof_pct": 99.7}
                ],
            }
            (cdir / "evolve_run.json").write_text(json.dumps(receipt), encoding="utf-8")
            (cdir / "broken.json").write_text("{not valid json", encoding="utf-8")

            loaded = sandrune_tui.collect_evolve_summary(cache_dir=cdir, evolve_dir=root / "e_empty")
            self.assertTrue(loaded.has_runs)
            self.assertEqual(loaded.receipt_count, 1)
            self.assertEqual(loaded.total_candidates, 42)
            self.assertEqual(loaded.tests_passed, 512)
            self.assertAlmostEqual(loaded.best_roof_pct, 99.7, places=2)
            self.assertAlmostEqual(loaded.best_speedup_pct, 14.2, places=2)
            self.assertGreaterEqual(len(loaded.climb_history), 5)

    def test_tui_once_cli_flags(self) -> None:
        out = io.StringIO()
        snap = self._sample_snapshot()
        with (
            redirect_stdout(out),
            mock.patch.object(sandrune_tui, "collect_snapshot", return_value=snap),
        ):
            rc = sandrune_tui.main(["--once", "--view", "evolve", "--width", "80", "--no-color"])
        self.assertEqual(rc, 0)
        self.assertIn("Evolve", out.getvalue())

    def test_curses_draw_dashboard_resize_and_interactive_keys(self) -> None:
        if not sandrune_tui.HAS_CURSES:
            self.skipTest("curses not available")
        snap = self._sample_snapshot()
        with mock.patch.object(sandrune_tui.curses, "color_pair", return_value=0):
            for h, w in ((10, 40), (14, 50), (24, 80), (36, 120)):
                for view in ("overview", "models", "fleet", "evolve"):
                    win = _FakeCursesWindow(h, w)
                    sandrune_tui.draw_dashboard(win, snap, 0, 0, "ok", view=view, wave_mode=1)
                    self.assertEqual(win.oob_violations, 0, f"OOB write at {w}x{h} view={view}")
                    self.assertEqual(win.bottom_right_violations, 0, f"Bottom-right write at {w}x{h} view={view}")

            # Exercise full interactive run_tui keybindings without a real TTY
            keys = [
                ord("2"),
                ord("j"),
                ord("3"),
                ord("j"),
                ord("4"),
                ord("k"),
                ord("?"),
                27,  # close help popup
                ord("p"),
                ord("r"),
                ord("1"),
                ord("q"),
            ]
            win = _FakeCursesWindow(28, 96, keys=keys)
            with (
                mock.patch.object(sandrune_tui, "init_colors"),
                mock.patch.object(sandrune_tui, "collect_snapshot", return_value=snap),
                mock.patch.object(sandrune_tui.curses, "curs_set"),
            ):
                sandrune_tui.run_tui(win, models_dir=None, interval=60.0)
            self.assertEqual(win.oob_violations, 0)
            self.assertEqual(win.bottom_right_violations, 0)


class TestOptInWebGUI(unittest.TestCase):
    def test_default_not_installed_and_fail_closed_serve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prefix = str(Path(tmp) / "ui")
            st = ui_server.ui_status(prefix=prefix)
            self.assertFalse(st["installed"])
            self.assertFalse(st["verified"])
            self.assertEqual(st["status"], "not_installed")
            self.assertIn("sandrunes ui install", st["hint"])

            with self.assertRaises(RuntimeError) as ctx:
                ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True)
            self.assertIn("sandrunes ui install", str(ctx.exception))

    def test_atomic_install_verify_tamper_detect_and_uninstall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prefix_p = Path(tmp) / "sandrune-ui"
            prefix = str(prefix_p)

            installed = ui_server.ui_install(prefix=prefix)
            self.assertTrue(installed["installed"])
            self.assertTrue(installed["verified"])
            self.assertEqual(installed["status"], "installed")
            self.assertLess(installed["bundle_bytes"], 150 * 1024)
            self.assertEqual(len(installed["sha256"]), 64)
            # No stray temp files left behind
            self.assertEqual(list(prefix_p.glob(".*.tmp.*")), [])

            # Tamper with index.html -> fail closed
            idx_p = prefix_p / "index.html"
            idx_p.write_bytes(idx_p.read_bytes() + b"\n<!-- tamper -->\n")
            corrupt = ui_server.ui_status(prefix=prefix)
            self.assertTrue(corrupt["installed"])
            self.assertFalse(corrupt["verified"])
            self.assertEqual(corrupt["status"], "corrupt")
            with self.assertRaises(RuntimeError):
                ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True)

            # Reinstall restores clean verified state
            reinstalled = ui_server.ui_install(prefix=prefix)
            self.assertTrue(reinstalled["verified"])

            # Uninstall removes files and directory cleanly
            un = ui_server.ui_uninstall(prefix=prefix)
            self.assertTrue(un["removed"])
            self.assertEqual(un["status"], "uninstalled")
            self.assertFalse(prefix_p.exists())

            # Protected path guard
            with self.assertRaises(ValueError):
                ui_server.ui_uninstall(prefix="/")

    def test_host_and_control_char_validation(self) -> None:
        self.assertEqual(ui_server.validate_host("127.0.0.1"), "127.0.0.1")
        self.assertEqual(ui_server.validate_host("::1"), "::1")
        self.assertEqual(ui_server.validate_host("localhost"), "localhost")
        for bad in ("-evil", "127.0.0.1\n", "bad host", "a;rm -rf /"):
            with self.assertRaises(ValueError):
                ui_server.validate_host(bad)

    def test_live_http_server_endpoints_and_read_only_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = str(root / "ui")
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "TinyTest-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 4096)

            cache_dir = root / "cache"
            cache_dir.mkdir()
            (cache_dir / "run1.json").write_text(
                json.dumps({
                    "device": "TestGPU",
                    "best_roof_pct": 99.6,
                    "climb_history": [98.5, 99.1, 99.6],
                    "corpus_summary": {"total_candidates": 10, "eligible_total": 9, "failing_total": 1},
                }),
                encoding="utf-8",
            )

            ui_server.ui_install(prefix=prefix)
            httpd, _ = ui_server.create_ui_server(
                host="127.0.0.1",
                port=0,
                prefix=prefix,
                models_dir=str(models_dir),
                allow_ephemeral_port=True,
                cache_dir=cache_dir,
                evolve_dir=root / "no_evolve",
            )
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. GET / serves verified HTML + security headers
                with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("text/html", resp.headers.get("Content-Type", ""))
                    self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                    self.assertEqual(resp.headers.get("X-Frame-Options"), "SAMEORIGIN")
                    self.assertEqual(resp.headers.get("Referrer-Policy"), "no-referrer")
                    body = resp.read().decode("utf-8")
                    self.assertIn("SandRunes", body)
                    self.assertIn("Auto Code Mode", body)

                # 2. HEAD /api/health
                req_head = urllib.request.Request(f"{base}/api/health", method="HEAD")
                with urllib.request.urlopen(req_head, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)

                # 3. GET /api/status
                with urllib.request.urlopen(f"{base}/api/status", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    st_json = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(st_json["service"], "sandrune-ui")
                    self.assertIn("vulkan", st_json)
                    self.assertIn("memory", st_json)
                    self.assertIn("thermal", st_json)
                    self.assertIn("units", st_json)

                # 4. GET /api/models
                with urllib.request.urlopen(f"{base}/api/models", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    md_json = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(md_json["models"]), 1)
                    self.assertEqual(md_json["models"][0]["display_name"], "TinyTest-Q4_K_M.gguf")
                    self.assertIn("sandrunes serve", md_json["models"][0]["serve_cmd"])

                # 5. GET /api/fleet
                with urllib.request.urlopen(f"{base}/api/fleet", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    fl_json = json.loads(resp.read().decode("utf-8"))
                    self.assertGreaterEqual(len(fl_json["machines"]), 6)
                    self.assertTrue(fl_json["machines"][0]["is_local"])

                # 6. GET /api/evolve
                with urllib.request.urlopen(f"{base}/api/evolve", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    ev_json = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(ev_json["has_runs"])
                    self.assertAlmostEqual(ev_json["best_roof_pct"], 99.6, places=2)
                    self.assertEqual(ev_json["floor_pct"], 99.0)
                    self.assertEqual(ev_json["goal_pct"], 99.9)

                # 7. Read-only enforcement: POST -> 405 with Allow header (never 429) + CSP header
                req_post = urllib.request.Request(f"{base}/api/status", data=b"{}", method="POST")
                with self.assertRaises(urllib.error.HTTPError) as err_ctx:
                    urllib.request.urlopen(req_post, timeout=5)
                self.assertEqual(err_ctx.exception.code, 405)
                self.assertEqual(err_ctx.exception.headers.get("Allow"), "GET, HEAD")
                self.assertIn("default-src 'none'", err_ctx.exception.headers.get("Content-Security-Policy", ""))

                # 8. Unknown path -> 404
                with self.assertRaises(urllib.error.HTTPError) as err_404:
                    urllib.request.urlopen(f"{base}/api/does-not-exist", timeout=5)
                self.assertEqual(err_404.exception.code, 404)
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=3)

    def test_tui_once_strict_width_bounds_and_ui_symlink_rejection(self) -> None:
        tui_path = str(TOOLS_DIR / "sandrune-tui")
        for width in (50, 80, 100):
            for view in ("overview", "models", "fleet", "evolve"):
                res = subprocess.run(
                    [sys.executable, tui_path, "--once", "--view", view, "--width", str(width)],
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                for ln in res.stdout.splitlines():
                    self.assertLessEqual(
                        len(ln), width, f"Overflow on view={view} width={width}: len={len(ln)} line={ln!r}"
                    )

        with tempfile.TemporaryDirectory() as tmp:
            real_dir = Path(tmp) / "real"
            real_dir.mkdir()
            (real_dir / "index.html").write_text("keep-me", encoding="utf-8")
            (real_dir / "manifest.json").write_text("{}", encoding="utf-8")
            sym_dir = Path(tmp) / "sym"
            sym_dir.symlink_to(real_dir)
            with self.assertRaises(ValueError):
                ui_server.ui_install(prefix=str(sym_dir))
            st_sym = ui_server.ui_status(prefix=str(sym_dir))
            self.assertFalse(st_sym["verified"])
            with self.assertRaises(ValueError):
                ui_server.ui_uninstall(prefix=str(sym_dir))
            self.assertEqual((real_dir / "index.html").read_text(encoding="utf-8"), "keep-me")
            self.assertTrue((real_dir / "manifest.json").is_file())
            self.assertTrue(sym_dir.is_symlink())

            ok_dir = Path(tmp) / "ok"
            ui_server.ui_install(prefix=str(ok_dir))
            (ok_dir / "index.html").unlink()
            (ok_dir / "index.html").symlink_to(TOOLS_DIR / "ui_assets" / "index.html")
            st_file_sym = ui_server.ui_status(prefix=str(ok_dir))
            self.assertFalse(st_file_sym["verified"])
            with self.assertRaises(RuntimeError):
                ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=str(ok_dir), allow_ephemeral_port=True)

    def test_tui_once_colored_ansi_clip_and_http_hardening(self) -> None:
        ansi_csi = re.compile(r"\x1b\[[0-9:;<=>?]*[ -/]*[@-~]")
        snap = TestBrailleWaveAndTUI()._sample_snapshot()
        for width in (50, 80, 100):
            for view in ("overview", "models", "fleet", "evolve"):
                out = sandrune_tui.render_once(snap, use_color=True, view=view, width=width)
                for ln in out.splitlines():
                    stripped = ansi_csi.sub("", ln)
                    self.assertNotIn("\x1b", stripped, f"Torn ANSI escape on view={view} width={width}: {ln!r}")
                    self.assertLessEqual(
                        len(stripped),
                        width,
                        f"Colored visible overflow on view={view} width={width}: len={len(stripped)} line={ln!r}",
                    )
                    sgr_seqs = [m.group(0) for m in ansi_csi.finditer(ln) if m.group(0).endswith("m")]
                    if sgr_seqs:
                        self.assertIn(
                            sgr_seqs[-1],
                            ("\x1b[0m", "\x1b[m"),
                            f"Unclosed ANSI SGR on view={view} width={width}: {ln!r}",
                        )

        import socket as _socket

        with tempfile.TemporaryDirectory() as tmp:
            prefix = str(Path(tmp) / "ui-harden")
            ui_server.ui_install(prefix=prefix)
            httpd, _ = ui_server.create_ui_server(
                host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True
            )
            port = httpd.server_address[1]

            def _boom() -> dict:
                raise OSError(2, "No such file", "/home/secret-user/private/model.gguf")

            httpd.provider.get_models = _boom  # type: ignore[method-assign]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                # 1. 500 JSON must not leak raw filesystem paths
                with self.assertRaises(urllib.error.HTTPError) as err_500:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/models", timeout=5)
                self.assertEqual(err_500.exception.code, 500)
                body_500 = json.loads(err_500.exception.read().decode("utf-8"))
                self.assertEqual(body_500.get("error"), "internal_error")
                self.assertEqual(body_500.get("detail"), "FileNotFoundError")
                self.assertNotIn("secret-user", json.dumps(body_500))

                # 2. OPTIONS / TRACE -> 405 JSON with Allow + CSP; unknown PROPFIND -> 501 JSON with Allow + CSP
                for method, expected_code in (("OPTIONS", 405), ("TRACE", 405), ("PROPFIND", 501)):
                    with _socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
                        sock.sendall(f"{method} /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode("ascii"))
                        raw = b""
                        while True:
                            chunk = sock.recv(4096)
                            if not chunk:
                                break
                            raw += chunk
                    head_txt, _, body_txt = raw.decode("utf-8", errors="replace").partition("\r\n\r\n")
                    self.assertIn(f" {expected_code} ", head_txt.splitlines()[0], head_txt)
                    self.assertIn("Allow: GET, HEAD", head_txt)
                    self.assertIn("Content-Security-Policy: default-src 'none'", head_txt)
                    self.assertIn("application/json", head_txt)
                    self.assertIsInstance(json.loads(body_txt), dict)
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=3)

    def test_cli_ui_subcommand_end_to_end(self) -> None:
        cli_path = str(TOOLS_DIR / "sandrune")
        with tempfile.TemporaryDirectory() as tmp:
            prefix = str(Path(tmp) / "ui-cli")
            # Status before install
            p1 = subprocess.run(
                [sys.executable, cli_path, "ui", "status", "--prefix", prefix],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(p1.returncode, 0)
            self.assertIn("not installed", p1.stdout)
            self.assertIn("sandrunes ui install", p1.stdout)

            # Serve fails closed before install
            p_fail = subprocess.run(
                [sys.executable, cli_path, "ui", "serve", "--prefix", prefix],
                capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(p_fail.returncode, 0)
            self.assertIn("sandrunes ui install", p_fail.stderr)

            # Install
            p2 = subprocess.run(
                [sys.executable, cli_path, "ui", "install", "--prefix", prefix, "--json"],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(p2.returncode, 0, p2.stderr)
            inst_obj = json.loads(p2.stdout)
            self.assertTrue(inst_obj["installed"])
            self.assertTrue(inst_obj["verified"])

            # Status after install
            p3 = subprocess.run(
                [sys.executable, cli_path, "ui", "status", "--prefix", prefix],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(p3.returncode, 0)
            self.assertIn("installed", p3.stdout)
            self.assertIn("SHA256", p3.stdout)

            # Uninstall
            p4 = subprocess.run(
                [sys.executable, cli_path, "ui", "uninstall", "--prefix", prefix],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(p4.returncode, 0)
            self.assertIn("Removed", p4.stdout)

            # Reject bad host
            p_host = subprocess.run(
                [sys.executable, cli_path, "ui", "serve", "--host", "-badhost", "--prefix", prefix],
                capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(p_host.returncode, 0)


class TestV62ShiftLeftGuardrails(unittest.TestCase):
    def test_cross_surface_v62_semantic_token_parity(self) -> None:
        web_html = (TOOLS_DIR / "ui_assets" / "index.html").read_text(encoding="ascii")
        self.assertIn("--accent:var(--euv-cyan)", web_html)
        self.assertNotIn("#asciiBg", web_html)
        self.assertIn(".cta{background:var(--euv-cyan)", web_html)

        dark_pal = sandrune_tui._palette("dark", 256)
        light_pal = sandrune_tui._palette("light", 256)
        # Distinct semantic roles (ACCENT, OK, WARN, ERR, META) in both dark and light TUI themes.
        self.assertEqual(len(set(dark_pal[:5])), 5, f"Dark TUI semantic slots must be distinct: {dark_pal}")
        self.assertEqual(len(set(light_pal[:5])), 5, f"Light TUI semantic slots must be distinct: {light_pal}")
        self.assertNotEqual(dark_pal[0], 223, "Dark TUI accent must not revert to beige 223")
        self.assertNotEqual(dark_pal[3], 79, "Dark TUI error slot must not revert to mint green 79")

        waybar_css = (TOOLS_DIR / "omarchy" / "waybar-sandrune.css").read_text(encoding="ascii")
        self.assertIn("@sr_warn_ink", waybar_css)

    def test_web_gui_live_endpoint_contract(self) -> None:
        web_html = (TOOLS_DIR / "ui_assets" / "index.html").read_text(encoding="ascii")
        ui_srv = (TOOLS_DIR / "ui_server.py").read_text(encoding="utf-8")
        mesh_router = (TOOLS_DIR / "mesh_router.py").read_text(encoding="utf-8")
        router_contract = {"/models", "/models/load", "/models/unload", "/v1/models", "/v1/chat/completions"}
        endpoints = sorted(set(re.findall(r"['\"](/(?:api|v1|models)(?:/[a-zA-Z0-9_{}.-]+)*)['\"]", web_html)))
        self.assertGreaterEqual(len(endpoints), 10)
        for ep in endpoints:
            if ep in router_contract or ep.startswith("/api/stt/"):
                continue
            self.assertTrue(
                ep in ui_srv or ep in mesh_router,
                f"Dead/drift endpoint in ui_assets/index.html: {ep}",
            )

    def test_bet4_and_bet5_local_ui_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prefix = str(Path(tmp) / "ui-bets")
            ui_server.ui_install(prefix=prefix)
            httpd, _ = ui_server.create_ui_server(
                host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True
            )
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Bet #4: GET /api/constrained-plan returns sandrune.constrained_matrix.v1
                with urllib.request.urlopen(f"{base}/api/constrained-plan?ram_gib=16&ctx=8192&kv_type=q8_0", timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    mat = json.loads(r.read().decode("utf-8"))
                self.assertEqual(mat.get("schema"), "sandrune.constrained_matrix.v1")
                self.assertIsInstance(mat.get("entries"), list)
                self.assertGreater(len(mat["entries"]), 0)

                # Bet #4 invalid query fails closed with 400
                with self.assertRaises(urllib.error.HTTPError) as err_bad:
                    urllib.request.urlopen(f"{base}/api/constrained-plan?ram_gib=-5", timeout=5)
                self.assertEqual(err_bad.exception.code, 400)

                # Bet #5: GET /api/fleet/plan returns sandrune.fleet_plan.v1
                with urllib.request.urlopen(f"{base}/api/fleet/plan?mode=auto&weights_gib=18&demo=1", timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    fp = json.loads(r.read().decode("utf-8"))
                self.assertEqual(fp.get("schema"), "sandrune.fleet_plan.v1")
                self.assertIn("execution_mode", fp)
                self.assertIn("tensor_parallel_gate", fp)

                # Bet #5 fail-closed 400 when requesting tensor_parallel over < 40 Gbps
                with self.assertRaises(urllib.error.HTTPError) as err_tp:
                    urllib.request.urlopen(f"{base}/api/fleet/plan?mode=tensor_parallel&weights_gib=18&demo=1", timeout=5)
                self.assertEqual(err_tp.exception.code, 400)

                # Bet #5 GET on failover-drill returns 405
                with self.assertRaises(urllib.error.HTTPError) as err_405:
                    urllib.request.urlopen(f"{base}/api/fleet/failover-drill", timeout=5)
                self.assertEqual(err_405.exception.code, 405)

                # Bet #5 POST /api/fleet/failover-drill returns SHA-256-sealed receipt
                req = urllib.request.Request(
                    f"{base}/api/fleet/failover-drill",
                    data=json.dumps({"weights_gib": 18, "mode": "auto", "demo": True}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Origin": base,
                        "Sec-Fetch-Site": "same-origin",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    rec = json.loads(r.read().decode("utf-8"))
                self.assertEqual(rec.get("schema"), "sandrune.fleet_failover_receipt.v1")
                self.assertIn(rec.get("outcome"), ("RECOVERED", "UNRECOVERABLE_CAPACITY_LOSS", "ABORTED_BUDGET_EXCEEDED"))
                self.assertEqual(rec.get("duplicate_replies"), 0)
                self.assertTrue(rec.get("receipt_sha256") or rec.get("sha256"))
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=3)

    def test_health_default_server_url_and_runner_models_proxy(self) -> None:
        import http.server as _hs
        import os as _os
        import socket as _sock
        from unittest import mock as _mock

        class _MockModels(_hs.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                if self.path not in ("/models/load", "/models/unload"):
                    self.send_response(404)
                    self.end_headers()
                    return
                origin = self.headers.get("Origin")
                if origin:
                    self.send_response(403)
                    self.end_headers()
                    return
                ln = int(self.headers.get("Content-Length") or "0")
                req_obj = json.loads(self.rfile.read(ln).decode("utf-8"))
                body = json.dumps({"success": True, "path": self.path, "model": req_obj.get("model")}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path != "/v1/models":
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps({"models": [{"name": "mock-minicpm5", "model": "mock-minicpm5"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        mock_srv = _hs.HTTPServer(("127.0.0.1", 0), _MockModels)
        mock_port = mock_srv.server_address[1]
        mock_thread = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        mock_thread.start()

        with _sock.socket() as _s:
            _s.bind(("127.0.0.1", 0))
            dead_port = _s.getsockname()[1]

        with tempfile.TemporaryDirectory() as tmp:
            prefix = str(Path(tmp) / "ui-proxy")
            ui_server.ui_install(prefix=prefix)
            httpd, _ = ui_server.create_ui_server(
                host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True
            )
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                with _mock.patch.dict(_os.environ, {"SANDRUNE_SERVER_URL": ""}, clear=False):
                    with urllib.request.urlopen(f"{base}/api/health", timeout=5) as r:
                        hl_unset = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(hl_unset.get("default_server_url"), ui_server.CODE_DEFAULT_SERVER_URL)
                    self.assertEqual(hl_unset.get("configured_server_url"), "")

                with _mock.patch.dict(_os.environ, {"SANDRUNE_SERVER_URL": f"http://127.0.0.1:{mock_port}"}):
                    with urllib.request.urlopen(f"{base}/api/health", timeout=5) as r:
                        hl = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(hl.get("default_server_url"), f"http://127.0.0.1:{mock_port}")
                    self.assertEqual(hl.get("configured_server_url"), f"http://127.0.0.1:{mock_port}")
                    with urllib.request.urlopen(f"{base}/api/runner/models", timeout=5) as r:
                        self.assertEqual(r.status, 200)
                        rm = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(rm.get("data"), [{"id": "mock-minicpm5"}])

                with _mock.patch.dict(_os.environ, {"SANDRUNE_SERVER_URL": "http://example.com:8080"}):
                    with urllib.request.urlopen(f"{base}/api/health", timeout=5) as r:
                        hl_fb = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(hl_fb.get("default_server_url"), ui_server.CODE_DEFAULT_SERVER_URL)
                    self.assertEqual(hl_fb.get("configured_server_url"), "")

                with self.assertRaises(urllib.error.HTTPError) as err_bad:
                    urllib.request.urlopen(
                        f"{base}/api/runner/models?server_url=http%3A%2F%2Fexample.com%3A8080", timeout=5
                    )
                self.assertEqual(err_bad.exception.code, 400)

                with self.assertRaises(urllib.error.HTTPError) as err_down:
                    urllib.request.urlopen(
                        f"{base}/api/runner/models?server_url=http%3A%2F%2F127.0.0.1%3A{dead_port}", timeout=5
                    )
                self.assertEqual(err_down.exception.code, 502)

                def _post_rm(payload):
                    req = urllib.request.Request(
                        f"{base}/api/runner/models",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Origin": base},
                        method="POST",
                    )
                    return urllib.request.urlopen(req, timeout=5)

                for act in ("load", "unload"):
                    with _post_rm({"server_url": f"http://127.0.0.1:{mock_port}", "action": act, "model": "mock-minicpm5"}) as r:
                        self.assertEqual(r.status, 200)
                        body = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(body["ok"])
                    self.assertEqual(body["action"], act)
                    self.assertEqual(body["upstream"]["path"], f"/models/{act}")

                for bad_pl in (
                    {"server_url": f"http://127.0.0.1:{mock_port}", "action": "delete", "model": "mock-minicpm5"},
                    {"server_url": "http://example.com:8080", "action": "load", "model": "mock-minicpm5"},
                    {"server_url": f"http://127.0.0.1:{mock_port}", "action": "load", "model": ""},
                ):
                    with self.assertRaises(urllib.error.HTTPError) as err_p:
                        _post_rm(bad_pl)
                    self.assertEqual(err_p.exception.code, 400)

                with self.assertRaises(urllib.error.HTTPError) as err_pdown:
                    _post_rm({"server_url": f"http://127.0.0.1:{dead_port}", "action": "unload", "model": "mock-minicpm5"})
                self.assertEqual(err_pdown.exception.code, 502)
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=3)
                mock_srv.shutdown()
                mock_srv.server_close()
                mock_thread.join(timeout=3)

    def test_tailnet_autocode_clamp_and_explicit_token_not_logged(self) -> None:
        import contextlib
        import io
        from unittest import mock as _mock

        html = (TOOLS_DIR / "ui_assets/index.html").read_text(encoding="ascii")
        self.assertIn("_loopHost", html)
        self.assertIn("loopbackClient:_loopHost", html)
        self.assertIn("autoCode:_loopHost", html)
        self.assertIn("state.autoCode&&state.loopbackClient", html)
        self.assertIn("if(S.loading)return", html)
        self.assertIn("!S.loopbackClient&&!S.selectedPeerId&&S.runnerUrl==='http://127.0.0.1:8080'", html)
        self.assertLess(len(html.encode("ascii")), 150 * 1024)

        chrome = shutil.which("chromium") or shutil.which("google-chrome")
        if chrome:
            checks = r"""
;(async()=>{
 const check=(ok,label)=>{if(!ok)throw Error(label)}
 const seen=[], urls=[]
 window.fetch=async(url,opts)=>{
  urls.push(String(url))
  if(url==='/api/chat/stream'){
   seen.push(JSON.parse(opts.body))
   return new Response('data: {"content":"ok","done":true}\n\n',{headers:{'Content-Type':'text/event-stream'}})
  }
  return new Response('{"data":[]}')
 }
 check(state.loopbackClient===false&&state.autoCode===false,'initial non-loopback state')
 state.loading=true
 await probeRunner()
 state.loading=false
 $('[data-ws="runner"]').click()
 await new Promise(r=>setTimeout(r,20))
 check(!urls.some(u=>u.startsWith('/api/runner/models')),'unexpected runner probe: '+urls.join(','))
 const cb=$('[data-chat-opt="autoCode"]')
 check(cb&&!cb.checked&&cb.disabled,'checkbox unchecked and disabled')
 state.autoCode=true
 state.runnerPrompt='hi'
 await sendPrompt()
 check(seen.length===1&&!seen[0].auto_code,'auto_code clamped off')
 document.body.dataset.tailnetResult='pass'
})().catch(err=>document.body.dataset.tailnetResult=String(err))
"""
            with tempfile.TemporaryDirectory() as tmp:
                page = Path(tmp) / "tailnet.html"
                page.write_text(html.replace("\nsyncAll()\n})()", "\nsyncAll()\n" + checks + "\n})()"))
                result = subprocess.run(
                    [chrome, "--headless", "--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu",
                     "--disable-background-networking", "--force-prefers-reduced-motion",
                     "--virtual-time-budget=3000", f"--user-data-dir={tmp}/profile", "--dump-dom", page.as_uri()],
                    capture_output=True, text=True, timeout=60, check=True,
                )
                match = re.search(r'data-tailnet-result="([^"]*)"', result.stdout)
                self.assertIsNotNone(match, result.stderr[-500:])
                self.assertEqual(match.group(1), "pass")

        for supplied, expect_logged in (
            ("explicit-caller-tok-value", False),
            ("auto", True),
            (None, True),
        ):
            with self.subTest(supplied=supplied):
                fake_httpd = _mock.Mock()
                fake_httpd.server_address = ("100.64.0.1", 8090)
                fake_httpd.auth_token = "generated-ephemeral-tok" if supplied in ("auto", None) else supplied
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with (
                    _mock.patch.object(
                        ui_server,
                        "create_ui_server",
                        return_value=(fake_httpd, {"version": "0.10.2", "bundle_bytes": 1000}),
                    ),
                    contextlib.redirect_stdout(out_buf),
                    contextlib.redirect_stderr(err_buf),
                ):
                    rc = ui_server.serve_ui(
                        host="100.64.0.1", port=8090, allow_tailnet=True, auth_token=supplied
                    )
                self.assertEqual(rc, 0)
                if expect_logged:
                    self.assertIn(f"Tailnet UI unlock token: {fake_httpd.auth_token}", err_buf.getvalue())
                else:
                    self.assertNotIn("Tailnet UI unlock token:", err_buf.getvalue())
                    self.assertNotIn(supplied, err_buf.getvalue())
                    self.assertNotIn(supplied, out_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
