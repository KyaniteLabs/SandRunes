#!/usr/bin/env python3
"""Unit and integration tests for SandRunes v4.1 TUI and opt-in Web GUI."""

from __future__ import annotations

import ast
import contextlib
import http.server
import io
import json
import os
import re
import shutil
import socket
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

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

TOOLS_DIR = _ts.SANDRUNE_DIR
sandrune_cli = _ts.load_cli_module("sandrune_cli_ui_test", "sandrune")
sandrune_tui = _ts.load_cli_module("sandrune_tui_v41_test", "sandrune-tui")
ui_server = _ts.load_cli_module("sandrune_ui_server_test", "ui_server.py")


def _sample_snapshot(evolve_summary=None) -> object:
    mem = sandrune_tui.MemInfo(total_gib=24.0, available_gib=16.5, swap_total_gib=4.0, swap_free_gib=3.5)
    th = sandrune_tui.ThermalInfo(ac_online=True, system_w=18.2, heatpipe_w=6.4, fan_rpms=[2100])
    vk = sandrune_tui.VulkanInfo(device="Apple M1 Pro (Honeykrisp)", driver="Mesa 27.0 Honeykrisp", api="1.4.303",
                                 subgroup_size=32, coopmat_live=True, push_descriptor=True, coopmat_status="ACTIVE", peak_bw_gbs=168.6)
    models = [sandrune_tui.ModelEntry(path=Path("/tmp/Qwen3-4B-Q4_K_M.gguf"), display_name="Qwen3-4B-Q4_K_M.gguf",
                                      size_bytes=int(2.3 * (1024 ** 3)), tag="FITS_CLEAN")]
    ev = evolve_summary if evolve_summary is not None else sandrune_tui.EvolveSummary()
    return sandrune_tui.Snapshot(timestamp=1734367000.0, mem=mem, thermal=th, vulkan=vk, units=[], models=models,
                                 model_dirs=[Path("/tmp")], sandrune_cli=None, evolve=ev, fleet=sandrune_tui.build_fleet_records(vk, ev))


def _start_ui(tc: unittest.TestCase, root: Path, **kw):
    prefix = str(root / "ui")
    ui_server.ui_install(prefix=prefix)
    httpd, _ = ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True, **kw)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    tc.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), thread.join(timeout=3)))
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


class TestProductionHygiene(unittest.TestCase):
    def test_zero_bare_asserts_in_production_python(self) -> None:
        for name in ("sandrune", "sandrune-tui", "ui_server.py"):
            path = TOOLS_DIR / name
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            self.assertEqual([n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)], [], name)

    def test_ui_bundle_size_and_no_external_cdn(self) -> None:
        html_path = TOOLS_DIR / "ui_assets" / "index.html"
        self.assertTrue(html_path.is_file())
        raw = html_path.read_bytes()
        self.assertTrue(4096 < len(raw) < 150 * 1024 and len(raw) < ui_server.UI_MAX_BUNDLE_BYTES)
        text = raw.decode("ascii")
        self.assertNotIn("data-mode=", text)
        self.assertIsNone(re.search(r"<script[^>]+src=", text, re.IGNORECASE))
        self.assertIsNone(re.search(r"<link[^>]+href=[\"']https?://", text, re.IGNORECASE))
        for bad in ("googleapis.com", "jsdelivr.net", "unpkg.com", "/home/"):
            self.assertNotIn(bad, text)
        for token in (
            "Silicon & Mesh", "Models", "Fleet", "Evolve", "Auto Code Mode",
            "/api/status", "/api/models", "/api/fleet", "/api/evolve",
            "98\\u2013100%", "floor 99.0", "goal 99.9", "data-theme", "clipboard", "data-silicon",
        ):
            self.assertIn(token, text, token)
        self.assertGreaterEqual(text.count("referrerPolicy:'same-origin'"), 3)

    def test_web_theme_contract(self) -> None:
        spec = (_ts.REPO_ROOT / "DESIGN-SYSTEM.md").read_text()
        html = (TOOLS_DIR / "ui_assets/index.html").read_text(encoding="ascii")
        for theme in ("dark", "light"):
            def _decls(source):
                block = source.split(f':root[data-theme="{theme}"] {{', 1)[1].split("}", 1)[0]
                pairs = re.findall(r"(--[\w-]+):\s*([^;]+);", block)
                self.assertEqual((len(pairs), len(dict(pairs))), (36, 36))
                self.assertEqual(sum(v.startswith("#") for _, v in pairs), 24)
                self.assertEqual(sum(v.startswith("rgba(") for _, v in pairs), 6)
                return dict(pairs)

            tokens = _decls(spec)
            self.assertEqual(_decls(html), tokens)
            for name in tokens:
                self.assertIn(f"var({name})", html)

    def test_waybar_stock_and_warning_styles(self) -> None:
        css = (TOOLS_DIR / "omarchy/waybar-sandrune.css").read_text(encoding="ascii")
        rules = dict(re.findall(r"^#custom-sandrune([\w.:]*)\s*\{([^}]+)\}", css, re.M))
        for key, needle in (("", "@foreground"), ("", "border-left-color: @sr_silica"), (".warn", "color: @sr_warn_ink"),
                            (".warn", "background-color: mix(@background, #F26B7A"), (":hover", "background-color:"), (".warn:hover", "background-color:")):
            self.assertIn(needle, rules[key])

    def _run_chrome(self, html_mod: str, regex: str, extra_flags: tuple[str, ...] = ()) -> re.Match[str]:
        chrome = shutil.which("chromium") or shutil.which("google-chrome")
        if not chrome:
            self.skipTest("Chromium required for browser test")
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "test.html"
            page.write_text(html_mod)
            res = subprocess.run(
                [chrome, "--headless", "--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu",
                 "--disable-background-networking", *extra_flags, "--virtual-time-budget=3000",
                 f"--user-data-dir={tmp}/profile", "--dump-dom", page.as_uri()],
                capture_output=True, text=True, timeout=60, check=True,
            )
            m = re.search(regex, res.stdout)
            self.assertIsNotNone(m, res.stderr[-500:])
            return m  # type: ignore[return-value]

    def test_live_chat_reduced_motion_navigation_and_focus(self) -> None:
        html = (TOOLS_DIR / "ui_assets/index.html").read_text(encoding="ascii")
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
 const write=async(index,str)=>{streams[index].c.enqueue(new TextEncoder().encode(str));await flush()}
 check(motion.matches,'reduced motion');unique();state.cmSession='test'
 click('[data-ws="runner"]')
 for(const mode of ['exec']){
  click('[data-cm-mode="'+mode+'"]');unique()
  const reset=$('[data-action="cm-reset"]');reset.focus();paint()
  check(document.activeElement.dataset.focusId===mode+'-reset','reset '+mode)
 }
 click('[data-cm-mode="prompt"]');unique()
 const prompt=$('[data-runner="prompt"]');prompt.focus();prompt.value='hello'
 prompt.dispatchEvent(new Event('input',{bubbles:true}));prompt.setSelectionRange(1,3);paint()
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
 send();await write(1,'data:{"content":"answer"}\n\n')
 check($('#webAnsTxt').textContent==='answer'&&$('[data-thinking]').hidden,'answer only')
 check($('#webStreamStat').textContent.startsWith('Answering'),'live status')
 click('[data-ws="overview"]');click('[data-ws="runner"]');send()
 await write(2,'data: {"content":"fresh"}\n\n');await write(1,'data: {"content":"stale","done":true}\n\n')
 check(streams[1].signal.aborted&&state.runnerBusy&&$('#webAnsTxt').textContent==='fresh','stale stream')
 await write(2,'data: {"done":true}\n\n')
 check(!state.runnerBusy&&$('#webStreamStat').textContent.startsWith('Complete'),'complete')
 document.body.dataset.chatResult='pass'
})().catch(err=>document.body.dataset.chatResult=String(err))
"""
        m = self._run_chrome(html.replace("\nsyncAll()\n})()", "\nsyncAll()\n" + checks + "\n})()"), r'data-chat-result="([^"]*)"', ("--force-prefers-reduced-motion",))
        self.assertEqual(m.group(1), "pass")

    def test_light_canvases_pause_resume_and_editor_escape(self) -> None:
        html = (TOOLS_DIR / "ui_assets/index.html").read_text(encoding="ascii")
        setup = "<script>const frames=new Map();let nextId=0;window.requestAnimationFrame=fn=>{frames.set(++nextId,fn);return nextId};window.cancelAnimationFrame=id=>frames.delete(id);localStorage.setItem('sandrune_theme','dark')</script>"
        checks = """<script>
const find=s=>document.querySelector(s)
find('[data-action="theme"]').click()
const checks=[document.documentElement.dataset.theme==='light']
for(const id of ['heroCanvas','dunePixel','sprAgx','sprDune','sprRune']){
 const cv=document.getElementById(id),px=cv.getContext('2d').getImageData(0,0,cv.width,cv.height).data
 let dark=0;for(let i=0;i<px.length;i+=4)if(Math.max(px[i],px[i+1],px[i+2])<50)dark++
 checks.push(dark<=cv.width*cv.height*0.01)
}
const b=find('#btnPause').getBoundingClientRect();checks.push(b.width>=44&&b.height>=44)
checks.push(find('#heroCanvas').getAttribute('aria-label').endsWith('2,3'))
find('#btnPause').click();checks.push(frames.size===0&&find('#btnPause').textContent==='Resume')
find('#btnPause').click();checks.push(frames.size===1&&find('#btnPause').textContent==='Pause')
find('[data-ws="runner"]').click();find('[data-cm-mode="exec"]').click()
const ed=find('[data-cm="code"]'),press=k=>ed.dispatchEvent(new KeyboardEvent('keydown',{key:k,bubbles:true,cancelable:true}))
checks.push(!press('Tab'),press('Escape'),press('Tab'))
find('[data-cm-mode="prompt"]').click();checks.push(!!find('#chatPlate'),!!find('[data-action="mic"]'))
document.body.dataset.results=JSON.stringify(checks)
</script>"""
        m = self._run_chrome(html.replace("<script>", setup + "<script>", 1).replace("</body>", checks + "</body>"), r'data-results="(\[.*?\])"')
        self.assertEqual(json.loads(m.group(1)), [True] * 15)


class TestBrailleWaveAndTUI(unittest.TestCase):
    def test_braille_wave_all_modes_evolve_bar_and_vernier(self) -> None:
        outputs = []
        for mode_idx in range(4):
            lines = sandrune_tui.render_braille_wave(cols=36, rows=4, mode_idx=mode_idx, phase=0.65, pct=99.7)
            self.assertEqual(len(lines), 4)
            self.assertTrue(all(len(ln) == 36 and all(0x2800 <= ord(c) <= 0x28FF for c in ln) for ln in lines))
            joined = "\n".join(lines)
            self.assertTrue(any(ord(c) > 0x2800 for c in joined))
            outputs.append(joined)
        self.assertEqual(len(set(outputs)), 4)
        empty = sandrune_tui.render_braille_wave(cols=30, rows=4, kind="evolve", history=None, candidate=None)
        hist = sandrune_tui.render_braille_wave(cols=30, rows=4, kind="evolve", history=[98.2, 98.7, 99.1, 99.5, 99.7], candidate=99.8)
        self.assertTrue(len(empty) == 4 and len(hist) == 4 and all(len(ln) == 30 for ln in empty))
        self.assertTrue(any(ord(c) > 0x2800 for ln in empty for c in ln))
        self.assertNotEqual("\n".join(empty), "\n".join(hist))
        self.assertEqual((sandrune_tui.braille_bar(0.0, 10), sandrune_tui.braille_bar(100.0, 10)), ("\u2800" * 10, "\u28ff" * 10))
        half = sandrune_tui.braille_bar(25.0, 10)
        self.assertTrue(len(half) == 10 and all(0x2800 <= ord(c) <= 0x28FF for c in half))
        vern = sandrune_tui.render_vernier_line(40, 99.7)
        self.assertTrue(len(vern) == 40 and all(s in vern for s in ("\u2502", "\u2503", "\u25c6")))

    def test_render_once_all_views_and_widths_and_cli(self) -> None:
        snap = _sample_snapshot()
        for view in ("overview", "models", "fleet", "evolve"):
            for width in (50, 80, 108):
                out = sandrune_tui.render_once(snap, use_color=False, view=view, width=width)
                self.assertIn("SANDRUNES", out)
                self.assertIn("Ove" if width < 80 else "Overview", out)
                if view == "overview":
                    for tok in ("MODE (3,7)", "Floor 99.0%", "Goal 99.9%", "16.50 / 24.00 GiB avail"):
                        self.assertIn(tok, out)
                elif view == "fleet":
                    self.assertTrue("*SLC" in out and "DRAM" in out)
                elif view == "evolve":
                    self.assertIn("No live evolution receipts found yet", out)
        buf = io.StringIO()
        with redirect_stdout(buf), mock.patch.object(sandrune_tui, "collect_snapshot", return_value=snap):
            self.assertEqual(sandrune_tui.main(["--once", "--view", "evolve", "--width", "80", "--no-color"]), 0)
        self.assertIn("Evolve", buf.getvalue())

    def test_evolve_receipt_reader_live_and_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty = sandrune_tui.collect_evolve_summary(cache_dir=root / "ce", evolve_dir=root / "ee")
            self.assertEqual((empty.has_runs, empty.receipt_count), (False, 0))
            cdir = root / "cache"
            cdir.mkdir()
            (cdir / "evolve_run.json").write_text(json.dumps({
                "device": "Steam Deck RDNA2", "best_roof_pct": 99.7, "climb_history": [98.4, 98.9, 99.2, 99.5, 99.7],
                "corpus_summary": {"total_candidates": 42, "eligible_total": 35, "failing_total": 7},
                "test_backend_ops_correctness": {"total_passed": 512, "total_failed": 0},
                "test_backend_ops_perf_abba": [{"regime": "rdna2|mul_mat_vec|f16|4096x1x4096", "e2e_abba_speedup_pct": 14.2, "roof_pct": 99.7}],
            }), encoding="utf-8")
            (cdir / "broken.json").write_text("{not valid json", encoding="utf-8")
            ld = sandrune_tui.collect_evolve_summary(cache_dir=cdir, evolve_dir=root / "ee")
            self.assertEqual((ld.has_runs, ld.receipt_count, ld.total_candidates, ld.tests_passed), (True, 1, 42, 512))
            self.assertAlmostEqual(ld.best_roof_pct, 99.7, places=2)
            self.assertAlmostEqual(ld.best_speedup_pct, 14.2, places=2)
            self.assertGreaterEqual(len(ld.climb_history), 5)

    def test_curses_draw_dashboard_resize_and_interactive_keys(self) -> None:
        if not sandrune_tui.HAS_CURSES:
            self.skipTest("curses not available")
        snap = _sample_snapshot()
        with mock.patch.object(sandrune_tui.curses, "color_pair", return_value=0):
            for h, w in ((10, 40), (14, 50), (24, 80), (36, 120)):
                for view in ("overview", "models", "fleet", "evolve"):
                    win = _ts.FakeCursesWin(h, w)
                    sandrune_tui.draw_dashboard(win, snap, 0, 0, "ok", view=view, wave_mode=1)
                    self.assertEqual((win.oob, win.br), (0, 0), f"{w}x{h} {view}")
            win = _ts.FakeCursesWin(28, 96, keys=[ord(c) for c in "2j3j4k?"] + [27] + [ord(c) for c in "pr1q"])
            with mock.patch.object(sandrune_tui, "init_colors"), mock.patch.object(sandrune_tui, "collect_snapshot", return_value=snap), mock.patch.object(sandrune_tui.curses, "curs_set"):
                sandrune_tui.run_tui(win, models_dir=None, interval=60.0)
            self.assertEqual((win.oob, win.br), (0, 0))


class TestOptInWebGUI(unittest.TestCase):
    def test_install_tamper_uninstall_and_host_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "sandrune-ui"
            prefix = str(pdir)
            st0 = ui_server.ui_status(prefix=prefix)
            self.assertEqual((st0["installed"], st0["verified"], st0["status"]), (False, False, "not_installed"))
            self.assertIn("sandrunes ui install", st0["hint"])
            with self.assertRaises(RuntimeError) as ctx:
                ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True)
            self.assertIn("sandrunes ui install", str(ctx.exception))
            inst = ui_server.ui_install(prefix=prefix)
            self.assertTrue(inst["installed"] and inst["verified"] and inst["status"] == "installed" and inst["bundle_bytes"] < 150 * 1024 and len(inst["sha256"]) == 64)
            self.assertEqual(list(pdir.glob(".*.tmp.*")), [])
            (pdir / "index.html").write_bytes((pdir / "index.html").read_bytes() + b"\n<!-- tamper -->\n")
            cor = ui_server.ui_status(prefix=prefix)
            self.assertEqual((cor["installed"], cor["verified"], cor["status"]), (True, False, "corrupt"))
            with self.assertRaises(RuntimeError):
                ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True)
            self.assertTrue(ui_server.ui_install(prefix=prefix)["verified"])
            un = ui_server.ui_uninstall(prefix=prefix)
            self.assertEqual((un["removed"], un["status"], pdir.exists()), (True, "uninstalled", False))
            with self.assertRaises(ValueError):
                ui_server.ui_uninstall(prefix="/")
        for h in ("127.0.0.1", "::1", "localhost"):
            self.assertEqual(ui_server.validate_host(h), h)
        for bad in ("-evil", "127.0.0.1\n", "bad host", "a;rm -rf /"):
            with self.assertRaises(ValueError):
                ui_server.validate_host(bad)

    def test_live_http_server_endpoints_and_read_only_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            (root / "models" / "TinyTest-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 4096)
            (root / "cache").mkdir()
            (root / "cache" / "run1.json").write_text(json.dumps({"device": "TestGPU", "best_roof_pct": 99.6, "climb_history": [98.5, 99.1, 99.6], "corpus_summary": {"total_candidates": 10, "eligible_total": 9, "failing_total": 1}}), encoding="utf-8")
            _, base = _start_ui(self, root, models_dir=str(root / "models"), cache_dir=root / "cache", evolve_dir=root / "no_evolve")
            with urllib.request.urlopen(f"{base}/", timeout=5) as r:
                body = r.read().decode("utf-8")
                self.assertEqual((r.status, r.headers.get("X-Content-Type-Options"), r.headers.get("X-Frame-Options"), r.headers.get("Referrer-Policy")), (200, "nosniff", "SAMEORIGIN", "no-referrer"))
                self.assertTrue("text/html" in r.headers.get("Content-Type", "") and "SandRunes" in body and "Auto Code Mode" in body)
            with urllib.request.urlopen(urllib.request.Request(f"{base}/api/health", method="HEAD"), timeout=5) as r:
                self.assertEqual(r.status, 200)
            st_j = json.loads(urllib.request.urlopen(f"{base}/api/status", timeout=5).read())
            self.assertEqual(st_j["service"], "sandrune-ui")
            self.assertTrue(all(k in st_j for k in ("vulkan", "memory", "thermal", "units")))
            md_j = json.loads(urllib.request.urlopen(f"{base}/api/models", timeout=5).read())
            self.assertEqual((len(md_j["models"]), md_j["models"][0]["display_name"]), (1, "TinyTest-Q4_K_M.gguf"))
            self.assertIn("sandrunes serve", md_j["models"][0]["serve_cmd"])
            fl_j = json.loads(urllib.request.urlopen(f"{base}/api/fleet", timeout=5).read())
            self.assertTrue(len(fl_j["machines"]) >= 6 and fl_j["machines"][0]["is_local"])
            ev_j = json.loads(urllib.request.urlopen(f"{base}/api/evolve", timeout=5).read())
            self.assertEqual((ev_j["has_runs"], ev_j["floor_pct"], ev_j["goal_pct"]), (True, 99.0, 99.9))
            self.assertAlmostEqual(ev_j["best_roof_pct"], 99.6, places=2)
            with self.assertRaises(urllib.error.HTTPError) as ec:
                urllib.request.urlopen(urllib.request.Request(f"{base}/api/status", data=b"{}", method="POST"), timeout=5)
            self.assertEqual((ec.exception.code, ec.exception.headers.get("Allow")), (405, "GET, HEAD"))
            self.assertIn("default-src 'none'", ec.exception.headers.get("Content-Security-Policy", ""))
            with self.assertRaises(urllib.error.HTTPError) as e404:
                urllib.request.urlopen(f"{base}/api/does-not-exist", timeout=5)
            self.assertEqual(e404.exception.code, 404)

    def test_tui_once_strict_width_bounds_and_ui_symlink_rejection(self) -> None:
        for width in (50, 80, 100):
            for view in ("overview", "models", "fleet", "evolve"):
                res = _ts.run_cli(["--once", "--view", view, "--width", str(width)], script="sandrune-tui", timeout=10)
                self.assertEqual(res.returncode, 0, res.stderr)
                for ln in res.stdout.splitlines():
                    self.assertLessEqual(len(ln), width, f"{view}/{width}: {ln!r}")
        with tempfile.TemporaryDirectory() as tmp:
            real_dir, sym_dir = Path(tmp) / "real", Path(tmp) / "sym"
            real_dir.mkdir()
            (real_dir / "index.html").write_text("keep-me", encoding="utf-8")
            (real_dir / "manifest.json").write_text("{}", encoding="utf-8")
            sym_dir.symlink_to(real_dir)
            with self.assertRaises(ValueError):
                ui_server.ui_install(prefix=str(sym_dir))
            self.assertFalse(ui_server.ui_status(prefix=str(sym_dir))["verified"])
            with self.assertRaises(ValueError):
                ui_server.ui_uninstall(prefix=str(sym_dir))
            self.assertEqual((real_dir / "index.html").read_text(encoding="utf-8"), "keep-me")
            self.assertTrue((real_dir / "manifest.json").is_file() and sym_dir.is_symlink())
            ok_dir = Path(tmp) / "ok"
            ui_server.ui_install(prefix=str(ok_dir))
            (ok_dir / "index.html").unlink()
            (ok_dir / "index.html").symlink_to(TOOLS_DIR / "ui_assets" / "index.html")
            self.assertFalse(ui_server.ui_status(prefix=str(ok_dir))["verified"])
            with self.assertRaises(RuntimeError):
                ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=str(ok_dir), allow_ephemeral_port=True)

    def test_tui_once_colored_ansi_clip_and_http_hardening(self) -> None:
        ansi_csi = re.compile(r"\x1b\[[0-9:;<=>?]*[ -/]*[@-~]")
        snap = _sample_snapshot()
        for width in (50, 80, 100):
            for view in ("overview", "models", "fleet", "evolve"):
                for ln in sandrune_tui.render_once(snap, use_color=True, view=view, width=width).splitlines():
                    stripped = ansi_csi.sub("", ln)
                    self.assertTrue("\x1b" not in stripped and len(stripped) <= width, f"{view}/{width}: {ln!r}")
                    sgr = [m.group(0) for m in ansi_csi.finditer(ln) if m.group(0).endswith("m")]
                    if sgr:
                        self.assertIn(sgr[-1], ("\x1b[0m", "\x1b[m"))
        with tempfile.TemporaryDirectory() as tmp:
            httpd, base = _start_ui(self, Path(tmp))
            httpd.provider.get_models = lambda: (_ for _ in ()).throw(OSError(2, "No such file", "/home/secret-user/private/model.gguf"))  # type: ignore[method-assign]
            with self.assertRaises(urllib.error.HTTPError) as e500:
                urllib.request.urlopen(f"{base}/api/models", timeout=5)
            body_500 = json.loads(e500.exception.read().decode("utf-8"))
            self.assertEqual((e500.exception.code, body_500.get("error"), body_500.get("detail")), (500, "internal_error", "FileNotFoundError"))
            self.assertNotIn("secret-user", json.dumps(body_500))
            for method, code in (("OPTIONS", 405), ("TRACE", 405), ("PROPFIND", 501)):
                with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=5) as sock:
                    sock.sendall(f"{method} /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode("ascii"))
                    chunks = []
                    while (c := sock.recv(4096)):
                        chunks.append(c)
                head, _, body = b"".join(chunks).decode("utf-8", errors="replace").partition("\r\n\r\n")
                self.assertTrue(f" {code} " in head.splitlines()[0] and "Allow: GET, HEAD" in head and "Content-Security-Policy: default-src 'none'" in head and "application/json" in head)
                self.assertIsInstance(json.loads(body), dict)

    def test_cli_ui_subcommand_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prefix = str(Path(tmp) / "ui-cli")
            p1 = _ts.run_cli(["ui", "status", "--prefix", prefix], timeout=10)
            self.assertTrue(p1.returncode == 0 and "not installed" in p1.stdout and "sandrunes ui install" in p1.stdout)
            pf = _ts.run_cli(["ui", "serve", "--prefix", prefix], timeout=10)
            self.assertTrue(pf.returncode != 0 and "sandrunes ui install" in pf.stderr)
            p2 = _ts.run_cli(["ui", "install", "--prefix", prefix, "--json"], timeout=10)
            self.assertEqual(p2.returncode, 0, p2.stderr)
            self.assertTrue(json.loads(p2.stdout)["installed"] and json.loads(p2.stdout)["verified"])
            p3 = _ts.run_cli(["ui", "status", "--prefix", prefix], timeout=10)
            self.assertTrue(p3.returncode == 0 and "installed" in p3.stdout and "SHA256" in p3.stdout)
            p4 = _ts.run_cli(["ui", "uninstall", "--prefix", prefix], timeout=10)
            self.assertTrue(p4.returncode == 0 and "Removed" in p4.stdout)
            self.assertNotEqual(_ts.run_cli(["ui", "serve", "--host", "-badhost", "--prefix", prefix], timeout=10).returncode, 0)


class TestV62ShiftLeftGuardrails(unittest.TestCase):
    def test_cross_surface_v62_semantic_token_parity(self) -> None:
        web_html = (TOOLS_DIR / "ui_assets" / "index.html").read_text(encoding="ascii")
        self.assertTrue("--accent:var(--euv-cyan)" in web_html and "#asciiBg" not in web_html and ".cta{background:var(--euv-cyan)" in web_html)
        dp, lp = sandrune_tui._palette("dark", 256), sandrune_tui._palette("light", 256)
        self.assertEqual((len(set(dp[:5])), len(set(lp[:5]))), (5, 5))
        self.assertTrue(dp[0] != 223 and dp[3] != 79)
        self.assertIn("@sr_warn_ink", (TOOLS_DIR / "omarchy" / "waybar-sandrune.css").read_text(encoding="ascii"))

    def test_web_gui_live_endpoint_contract(self) -> None:
        web_html = (TOOLS_DIR / "ui_assets" / "index.html").read_text(encoding="ascii")
        ui_srv, mesh_r = (TOOLS_DIR / "ui_server.py").read_text(encoding="utf-8"), (TOOLS_DIR / "mesh_router.py").read_text(encoding="utf-8")
        exempt = {"/models", "/models/load", "/models/unload", "/v1/models", "/v1/chat/completions"}
        eps = sorted(set(re.findall(r"['\"](/(?:api|v1|models)(?:/[a-zA-Z0-9_{}.-]+)*)['\"]", web_html)))
        self.assertGreaterEqual(len(eps), 10)
        for ep in eps:
            if ep not in exempt and not ep.startswith("/api/stt/"):
                self.assertTrue(ep in ui_srv or ep in mesh_r, f"Dead endpoint: {ep}")

    def test_bet4_and_bet5_local_ui_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, base = _start_ui(self, Path(tmp))
            mat = json.loads(urllib.request.urlopen(f"{base}/api/constrained-plan?ram_gib=16&ctx=8192&kv_type=q8_0", timeout=5).read())
            self.assertTrue(mat.get("schema") == "sandrune.constrained_matrix.v1" and isinstance(mat.get("entries"), list) and mat["entries"])
            with self.assertRaises(urllib.error.HTTPError) as eb:
                urllib.request.urlopen(f"{base}/api/constrained-plan?ram_gib=-5", timeout=5)
            self.assertEqual(eb.exception.code, 400)
            fp = json.loads(urllib.request.urlopen(f"{base}/api/fleet/plan?mode=auto&weights_gib=18&demo=1", timeout=5).read())
            self.assertTrue(fp.get("schema") == "sandrune.fleet_plan.v1" and "execution_mode" in fp and "tensor_parallel_gate" in fp)
            for url, code in ((f"{base}/api/fleet/plan?mode=tensor_parallel&weights_gib=18&demo=1", 400), (f"{base}/api/fleet/failover-drill", 405)):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(url, timeout=5)
                self.assertEqual(e.exception.code, code)
            req = urllib.request.Request(f"{base}/api/fleet/failover-drill", data=json.dumps({"weights_gib": 18, "mode": "auto", "demo": True}).encode(),
                                         headers={"Content-Type": "application/json", "Origin": base, "Sec-Fetch-Site": "same-origin"}, method="POST")
            rec = json.loads(urllib.request.urlopen(req, timeout=5).read())
            self.assertEqual((rec.get("schema"), rec.get("duplicate_replies")), ("sandrune.fleet_failover_receipt.v1", 0))
            self.assertIn(rec.get("outcome"), ("RECOVERED", "UNRECOVERABLE_CAPACITY_LOSS", "ABORTED_BUDGET_EXCEEDED"))
            self.assertTrue(rec.get("receipt_sha256") or rec.get("sha256"))

    def test_health_default_server_url_and_runner_models_proxy(self) -> None:
        class _MockModels(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _reply(self, code, obj):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if self.path not in ("/models/load", "/models/unload"):
                    return self.send_error(404)
                if self.headers.get("Origin"):
                    return self.send_error(403)
                req_obj = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or "0")))
                self._reply(200, {"success": True, "path": self.path, "model": req_obj.get("model")})

            def do_GET(self):
                if self.path != "/v1/models":
                    return self.send_error(404)
                self._reply(200, {"models": [{"name": "mock-minicpm5", "model": "mock-minicpm5"}]})

        with _ts.EphemeralHTTPTestServer(_MockModels) as ms, tempfile.TemporaryDirectory() as tmp:
            dead_port = _ts.pick_free_port()
            _, base = _start_ui(self, Path(tmp))
            with mock.patch.dict(os.environ, {"SANDRUNE_SERVER_URL": ""}, clear=False):
                hl = json.loads(urllib.request.urlopen(f"{base}/api/health", timeout=5).read())
                self.assertEqual((hl.get("default_server_url"), hl.get("configured_server_url")), (ui_server.CODE_DEFAULT_SERVER_URL, ""))
            with mock.patch.dict(os.environ, {"SANDRUNE_SERVER_URL": ms.base_url}):
                hl = json.loads(urllib.request.urlopen(f"{base}/api/health", timeout=5).read())
                self.assertEqual((hl.get("default_server_url"), hl.get("configured_server_url")), (ms.base_url, ms.base_url))
                rm = json.loads(urllib.request.urlopen(f"{base}/api/runner/models", timeout=5).read())
                self.assertEqual(rm.get("data"), [{"id": "mock-minicpm5"}])
            with mock.patch.dict(os.environ, {"SANDRUNE_SERVER_URL": "http://example.com:8080"}):
                hl = json.loads(urllib.request.urlopen(f"{base}/api/health", timeout=5).read())
                self.assertEqual((hl.get("default_server_url"), hl.get("configured_server_url")), (ui_server.CODE_DEFAULT_SERVER_URL, ""))
            for q, code in (("http%3A%2F%2Fexample.com%3A8080", 400), (f"http%3A%2F%2F127.0.0.1%3A{dead_port}", 502)):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(f"{base}/api/runner/models?server_url={q}", timeout=5)
                self.assertEqual(e.exception.code, code)

            def _post_rm(pl):
                return urllib.request.urlopen(urllib.request.Request(f"{base}/api/runner/models", data=json.dumps(pl).encode(), headers={"Content-Type": "application/json", "Origin": base}, method="POST"), timeout=5)

            for act in ("load", "unload"):
                body = json.loads(_post_rm({"server_url": ms.base_url, "action": act, "model": "mock-minicpm5"}).read())
                self.assertEqual((body["ok"], body["action"], body["upstream"]["path"]), (True, act, f"/models/{act}"))
            for bad_pl, code in (
                ({"server_url": ms.base_url, "action": "delete", "model": "mock-minicpm5"}, 400),
                ({"server_url": "http://example.com:8080", "action": "load", "model": "mock-minicpm5"}, 400),
                ({"server_url": ms.base_url, "action": "load", "model": ""}, 400),
                ({"server_url": f"http://127.0.0.1:{dead_port}", "action": "unload", "model": "mock-minicpm5"}, 502),
            ):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    _post_rm(bad_pl)
                self.assertEqual(e.exception.code, code)

    def test_tailnet_autocode_clamp_and_explicit_token_not_logged(self) -> None:
        html = (TOOLS_DIR / "ui_assets/index.html").read_text(encoding="ascii")
        for tok in ("_loopHost", "loopbackClient:_loopHost", "autoCode:_loopHost", "state.autoCode&&state.loopbackClient",
                    "if(S.loading)return", "!S.loopbackClient&&!S.selectedPeerId&&S.runnerUrl==='http://127.0.0.1:8080'"):
            self.assertIn(tok, html)
        self.assertLess(len(html.encode("ascii")), 150 * 1024)
        chrome = shutil.which("chromium") or shutil.which("google-chrome")
        if chrome:
            checks = r"""
;(async()=>{
 const check=(ok,label)=>{if(!ok)throw Error(label)}
 const seen=[], urls=[]
 window.fetch=async(url,opts)=>{
  urls.push(String(url))
  if(url==='/api/chat/stream'){seen.push(JSON.parse(opts.body));return new Response('data: {"content":"ok","done":true}\n\n',{headers:{'Content-Type':'text/event-stream'}})}
  return new Response('{"data":[]}')
 }
 check(state.loopbackClient===false&&state.autoCode===false,'initial non-loopback state')
 state.loading=true;await probeRunner();state.loading=false
 $('[data-ws="runner"]').click();await new Promise(r=>setTimeout(r,20))
 check(!urls.some(u=>u.startsWith('/api/runner/models')),'unexpected runner probe: '+urls.join(','))
 const cb=$('[data-chat-opt="autoCode"]');check(cb&&!cb.checked&&cb.disabled,'checkbox unchecked and disabled')
 state.autoCode=true;state.runnerPrompt='hi';await sendPrompt()
 check(seen.length===1&&!seen[0].auto_code,'auto_code clamped off')
 document.body.dataset.tailnetResult='pass'
})().catch(err=>document.body.dataset.tailnetResult=String(err))
"""
            with tempfile.TemporaryDirectory() as tmp:
                page = Path(tmp) / "tailnet.html"
                page.write_text(html.replace("\nsyncAll()\n})()", "\nsyncAll()\n" + checks + "\n})()"))
                res = subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu",
                                      "--disable-background-networking", "--force-prefers-reduced-motion",
                                      "--virtual-time-budget=3000", f"--user-data-dir={tmp}/profile", "--dump-dom", page.as_uri()],
                                     capture_output=True, text=True, timeout=60, check=True)
                m = re.search(r'data-tailnet-result="([^"]*)"', res.stdout)
                self.assertEqual(m.group(1) if m else None, "pass")
        for supplied, expect_logged in (("explicit-caller-tok-value", False), ("auto", True), (None, True)):
            with self.subTest(supplied=supplied):
                fake_httpd = mock.Mock(server_address=("100.64.0.1", 8090), auth_token="generated-ephemeral-tok" if supplied in ("auto", None) else supplied)
                out_b, err_b = io.StringIO(), io.StringIO()
                with mock.patch.object(ui_server, "create_ui_server", return_value=(fake_httpd, {"version": "0.10.2", "bundle_bytes": 1000})), \
                        contextlib.redirect_stdout(out_b), contextlib.redirect_stderr(err_b):
                    self.assertEqual(ui_server.serve_ui(host="100.64.0.1", port=8090, allow_tailnet=True, auth_token=supplied), 0)
                if expect_logged:
                    self.assertIn(f"Tailnet UI unlock token: {fake_httpd.auth_token}", err_b.getvalue())
                else:
                    self.assertTrue("Tailnet UI unlock token:" not in err_b.getvalue() and supplied not in err_b.getvalue() and supplied not in out_b.getvalue())


if __name__ == "__main__":
    unittest.main()
