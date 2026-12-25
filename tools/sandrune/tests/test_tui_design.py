"""Terminal design and live input regression tests."""
import ast
import io
import itertools
import json
import os
import select
import signal
import subprocess
import sys
import time
import unittest
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from tools.sandrune.tests.test_sandrune_ui_and_tui import sandrune_tui as tui

_FakeCursesWindow = _ts.FakeCursesWin

SCRIPT = _ts.SANDRUNE_DIR / "sandrune-tui"


def snapshot():
    snap = tui.Snapshot(0, tui.MemInfo(16, 4), tui.ThermalInfo(), tui.VulkanInfo(), [], [], [], None)
    snap.recommend = "Local"
    snap.vram = {"backend": "nvidia_vram", "total_gib": 8, "free_gib": 6}
    snap.evolve.best_roof_pct = 99.5
    return snap


class DesignTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, LC_ALL="C.UTF-8", NO_COLOR="", TERM="xterm-256color")
        env.start()
        self.addCleanup(env.stop)

    def test_ascii_sweep_compact_nodal_dunes_pins_meters_and_theme(self):
        self.assertFalse(any(isinstance(node, ast.Assert) for node in ast.walk(ast.parse(SCRIPT.read_text("ascii")))))
        self.assertEqual([len(row) for row in tui.WORDMARK], [75] * 5)
        for row in range(5):
            self.assertEqual((tui.sunlight(16 + 3 * row, row, 20), tui.sunlight(20 + 3 * row, row, 20)), (tui.C_WAVE_BRIGHT, tui.C_EUV))
        self.assertEqual(tui.sunlight(25, 3, 0), tui.C_ACCENT)
        self.assertNotEqual(list(tui.banner_spans(20)), list(tui.banner_spans(25)))

        for w in (50, 79, 80, 120):
            out = tui.render_once(snapshot(), width=w)
            self.assertTrue("SANDRUNES" in out and (tui.WORDMARK[0] in out) == (w >= 80) and ("MACRO DIE" in out) == (w >= 80) and all(len(line) <= w for line in out.splitlines()))

        fields = [tui.chladni(22, 5, m, 10) for m in (1, 2, 3)]
        self.assertEqual(len({tuple(g) for g in fields}), 3)
        for g in fields:
            self.assertTrue(all(len(r) == 22 for r in g) and all(0x2800 <= ord(c) <= 0x28FF for c in "".join(g)) and (ord(g[0][0]) & 1) and (ord(g[-1][-1]) & 128))
        self.assertEqual((tui.chladni(22, 5, 2, 10, 1, 0), tui.chladni(22, 5, 2, 10, 1, 1)), (fields[0], fields[1]))
        self.assertTrue(tui.chladni(22, 5, 2, 10, 1, 0.5) not in fields and tui.chladni(22, 5, 1, 45) != fields[0])

        rows = tui.dunes(26, 0)
        self.assertTrue(len(rows) == 4 and all(len(r) == 26 and set(r) <= set(tui.QUADRANTS) for r in rows) and (tui.QUADRANTS.index(rows[0][0]) & 1) and rows[0] != tui.dunes(26, 2)[0] and rows[2] != tui.dunes(26, 90)[2])

        positions = []
        for frame in range(0, 28, 2):
            pins = [(y, x) for y, x, text, color in tui.inspection(80, 1, frame) if color == tui.C_EUV and text in ("\u252c", "\u2534")]
            self.assertEqual(len(pins), 1)
            positions.extend(pins)
        self.assertEqual((len(set(positions)), positions[0][1]), (14, positions[-1][1]))

        for i in range(9):
            self.assertEqual(tui.progress_bar(i / 8, 1), tui.BLOCKS[i])
        self.assertEqual(tui.progress_bar(2, 4), "\u2588" * 4)
        line = tui.meters(snapshot(), 80)
        self.assertTrue(all(tok in line for tok in ("99.5%", "VRAM", "25.0%")))

        with mock.patch.dict(os.environ, COLORFGBG="0;15", SANDRUNE_THEME="light"):
            self.assertEqual((tui.parse_args([]).theme, tui.parse_args(["--theme", "dark"]).theme, tui._palette("auto")), ("light", "dark", tui._palette("light")))
        light, dark = [tui.render_once(snapshot(), True, theme=t) for t in ("light", "dark")]
        self.assertTrue(light != dark and tui._ANSI_CSI_RE.sub("", light) == tui._ANSI_CSI_RE.sub("", dark))
        with mock.patch.dict(os.environ, NO_COLOR="1"):
            self.assertNotIn("\033", tui.render_once(snapshot(), use_color=True))
        c_out = subprocess.check_output([sys.executable, SCRIPT, "--once"], env=dict(os.environ, LC_ALL="C", PYTHONUTF8="0"), timeout=15)
        self.assertTrue(c_out.isascii() and b"128x128" in c_out)

    def test_curses_drawing_keys_chat_modes_and_voice(self):
        win = _FakeCursesWindow(4, 20)
        tui.safe_addstr(win, 3, 19, "X")
        tui.safe_addstr(win, 3, 17, "ABC")
        self.assertEqual((win.writes, win.br), ([(3, 17, "AB")], 0))
        tui.draw_box(win, 0, 0, 3, 5)
        self.assertTrue((0, 0, "\u250c\u2500\u2500\u2500\u2510") in win.writes and (2, 0, "\u2514\u2500\u2500\u2500\u2518") in win.writes)

        win_k = _FakeCursesWindow(24, 80, list(map(ord, "ppwwwq")))
        keys = []
        win_k.refresh = lambda: keys.extend(text for y, _, text in win_k.writes if y == 23)
        with (mock.patch.object(tui, "collect_snapshot", return_value=snapshot()), mock.patch.object(tui, "init_colors"), mock.patch.object(tui.curses, "curs_set"), mock.patch.object(tui.curses, "color_pair", return_value=0), mock.patch.object(tui.time, "monotonic", side_effect=itertools.count()), mock.patch.object(tui, "draw_dashboard", wraps=tui.draw_dashboard) as draw):
            tui.run_tui(win_k, None, 60)
        args = [c.kwargs for c in draw.call_args_list]
        self.assertEqual(([a["phase"] for a in args[:3]], [a["wave_mode"] for a in args[-3:]]), ([1, 1, 2], [2, 2, 2]))
        self.assertTrue("[p] pause" in keys[0] and "[p] resume" in keys[1])

        cm = tui.CodeModeState()
        data = "".join("data: " + json.dumps({"choices": [{"delta": d}]}) + "\n\n" for d in ({"reasoning_content": "python"}, {"reasoning_content": "\nprint(1)"}, {"content": "Answer"}, {"content": " only"}))
        with mock.patch.object(tui.http.client, "HTTPConnection") as conn, mock.patch.object(tui, "run_code_recipe") as run:
            resp = conn.return_value.getresponse.return_value.__enter__.return_value
            resp.status = 200
            resp.readline.side_effect = io.BytesIO((data + "data: [DONE]\n").encode()).readline
            cm.chat.request("hello")
            body = json.loads(conn.return_value.request.call_args.args[2])
            self.assertEqual((body["stream"], body["messages"]), (True, [{"role": "user", "content": "hello"}]))
            run.assert_not_called()
        thought, answer = cm.chat.ticker(60)
        self.assertTrue("[THINK 02t]" in thought and "print(1)" in thought and answer == "[STREAM] Answer only" and cm.result_lines == [])

        cm_t = tui.CodeModeState(open=True)
        cm_t.chat.receive(io.BytesIO(b'data: {"choices":[{"delta":{"reasoning_content":"draft","content":"final"}}]}\ndata: {"usage":{"completion_tokens_details":{"reasoning_tokens":7}}}\ndata: [DONE]\n'))
        with mock.patch.object(tui.curses, "color_pair", return_value=0):
            for h, w in ((4, 20), (13, 51), (24, 80), (3, 120), (60, 200)):
                wt = _FakeCursesWindow(h, w)
                tui.draw_code_mode_overlay(wt, cm_t)
                self.assertEqual(wt.br + wt.oob, 0)
                if h >= 13:
                    lines = [ln for _, _, ln in wt.writes]
                    self.assertTrue("[THINK 07t] draft" in lines and "[STREAM] final" in lines)

        snap, cm_m = snapshot(), tui.CodeModeState()
        for roof, mode in ((None, 0), (98.99, 0), (99, 2), (99.89, 2), (99.9, 3)):
            snap.evolve.best_roof_pct = roof
            self.assertEqual(tui.live_wave_mode(snap, cm_m), mode)
        snap.evolve.best_roof_pct = None
        snap.units = [tui.ServiceUnit("local", "loaded", "active", "running")]
        self.assertEqual(tui.live_wave_mode(snap, cm_m), 1)
        snap.units.clear()
        cm_m.speech = mock.Mock(active_session_id=1)
        self.assertEqual(tui.live_wave_mode(snap, cm_m), 1)
        cm_m.speech.active_session_id = None
        cm_m.chat.busy, cm_m.chat.thinking = True, "reason"
        self.assertEqual(tui.live_wave_mode(snap, cm_m), 2)
        cm_m.chat.answer = "answer"
        self.assertEqual(tui.live_wave_mode(snap, cm_m), 1)
        cm_m.chat.busy = False
        self.assertEqual(tui.live_wave_mode(snap, cm_m), 0)

        for key in (ord("v"), 22):
            wv = _FakeCursesWindow(24, 80, [key, ord("q"), ord("q")])
            speech = mock.Mock(text="", status="", active_session_id=None)
            speech.start.side_effect = lambda draft: setattr(speech, "active_session_id", 1)
            speech.stop.side_effect = lambda cancel: setattr(speech, "active_session_id", None)
            with (mock.patch.object(tui, "collect_snapshot", return_value=snap), mock.patch.object(tui, "init_colors"), mock.patch.object(tui.curses, "curs_set"), mock.patch.object(tui, "load_code_mode_manifest", return_value=(None, "")), mock.patch.object(tui, "_load_dictation", return_value=speech), mock.patch.object(tui, "_send_prompt") as send, mock.patch.object(tui, "draw_code_mode_overlay"), mock.patch.object(tui, "draw_dashboard") as draw):
                tui.run_tui(wv, None, 60)
            self.assertEqual([c.kwargs["wave_mode"] for c in draw.call_args_list], [0, 1, 0])
            speech.start.assert_called_once_with("")
            speech.stop.assert_called_once_with(False)
            send.assert_not_called()

        with self.assertRaisesRegex(ValueError, "ended"):
            tui.ChatStream().receive(io.BytesIO(b": ping\n\n"))
        cm_p = tui.CodeModeState(editing=True)
        for key in b"12q/c":
            cm_p.prompt_key(key)
        self.assertEqual(cm_p.draft, "12q/c")
        cm_p.prompt_key(27)
        self.assertEqual((cm_p.editing, cm_p.chat.busy), (False, False))


@unittest.skipUnless(os.name == "posix" and tui.HAS_CURSES, "requires Unix terminal")
class TerminalTests(unittest.TestCase):
    def run_terminal(self, storm=False, **overrides):
        import fcntl
        import pty
        import struct
        import termios

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        env = dict(os.environ, TERM="xterm-256color", LC_ALL="C.UTF-8", NO_COLOR="")
        env.update(overrides)
        out = bytearray()

        def resize(w, h):
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", h, w, 0, 0))

        def drain(sec):
            end = time.monotonic() + sec
            while time.monotonic() < end:
                if not select.select([master], [], [], max(0, end - time.monotonic()))[0]:
                    break
                out.extend(os.read(master, 65536))

        resize(80, 24)
        with subprocess.Popen([sys.executable, SCRIPT], stdin=slave, stdout=slave, stderr=slave, env=env) as proc:
            try:
                end, marker = time.monotonic() + 12, (b"[p] pause" if storm else b"SANDRUNES")
                while marker not in out and proc.poll() is None and time.monotonic() < end:
                    drain(0.05)
                if storm:
                    self.assertIn(b"[p] pause", out)
                    for delay in (0.2, 0.01, 0.01, 0.01):
                        for w, h in ((20, 4), (51, 13), (80, 24), (120, 3), (200, 60)):
                            resize(w, h)
                            proc.send_signal(signal.SIGWINCH)
                            drain(delay)
                    os.write(master, b"pwpq")
                end = time.monotonic() + 5
                while proc.poll() is None and time.monotonic() < end:
                    drain(0.05)
                drain(0.05)
                self.assertEqual(proc.poll(), 0, out[-512:])
            finally:
                if proc.poll() is None:
                    proc.kill()
        self.assertTrue(b"SANDRUNES" in out and b"Traceback" not in out and b"curses.error" not in out)
        return out

    def test_terminal_storm_env_colors_sse_and_once(self):
        self.assertIn(b"terminal too small", self.run_terminal(storm=True))
        self.assertNotIn(b"\x1b", self.run_terminal(TERM=""))
        self.assertNotIn(b"\x1b", self.run_terminal(NO_COLOR="1"))

        for w in (50, 60, 79, 80, 100, 120):
            occ = {}
            for y, x, text, _ in tui.inspection(w, 1, 3.0):
                self.assertTrue(x >= 0 and x + len(text) <= w, f"overflow width={w}: y={y} x={x} {text!r}")
                row = occ.setdefault(y, set())
                for col in range(x, x + len(text)):
                    self.assertNotIn(col, row, f"overlap width={w} y={y} col={col} {text!r}")
                    row.add(col)

        for theme in ("light", "dark"):
            pairs = []
            with (mock.patch.object(tui, "HAS_CURSES", True), mock.patch.object(tui.curses, "has_colors", return_value=True), mock.patch.object(tui.curses, "start_color"), mock.patch.object(tui.curses, "use_default_colors"), mock.patch.object(tui.curses, "init_pair", side_effect=lambda p, fg, bg: pairs.append((p, fg, bg))), mock.patch.object(tui.curses, "COLORS", 256, create=True), mock.patch.object(tui.curses, "COLOR_PAIRS", 64, create=True)):
                tui.init_colors(theme)
            self.assertEqual([fg for _, fg, _ in pairs], list(tui._palette(theme, 256)))

        win = _FakeCursesWindow(24, 80, [ord("q")])
        with (mock.patch.object(tui, "collect_snapshot", return_value=snapshot()), mock.patch.object(tui, "init_colors") as ic, mock.patch.object(tui.curses, "curs_set"), mock.patch.object(tui.curses, "color_pair", return_value=0)):
            tui.run_tui(win, None, 60, theme="light")
        ic.assert_called_once_with("light")

        cm = tui.CodeModeState()
        cm.chat.receive(io.BytesIO(b'data: null\ndata: []\ndata: "hello"\ndata: {"choices": ["bad"]}\ndata: {"choices": [{}]}\ndata: {"choices": [{"delta": {"content": "ok"}}]}\ndata: [DONE]\n'))
        self.assertEqual(cm.chat.answer, "ok")

        for w in (50, 79, 80):
            res = subprocess.run([sys.executable, str(SCRIPT), "--once", "--theme", "light", "--width", str(w), "--no-color"], capture_output=True, text=True, timeout=15)
            self.assertTrue(res.returncode == 0 and "Traceback" not in res.stdout + res.stderr, res.stderr)
            self.assertTrue(all(len(ln) <= w for ln in res.stdout.splitlines()))


if __name__ == "__main__":
    unittest.main()
