"""Terminal design and live input regression tests."""
import ast
import io
import itertools
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
import unittest
from unittest import mock

from tools.sandrune.tests.test_sandrune_ui_and_tui import _FakeCursesWindow, sandrune_tui as tui

SCRIPT = Path(__file__).resolve().parents[1] / "sandrune-tui"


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

    def test_source_ascii_and_no_asserts(self):
        tree = ast.parse(SCRIPT.read_text("ascii"))
        self.assertFalse(any(isinstance(node, ast.Assert) for node in ast.walk(tree)))

    def test_diagonal_sweep(self):
        self.assertEqual([len(row) for row in tui.WORDMARK], [75] * 5)
        for row in range(5):
            self.assertEqual(tui.sunlight(16 + 3 * row, row, 20), tui.C_WAVE_BRIGHT)
            self.assertEqual(tui.sunlight(20 + 3 * row, row, 20), tui.C_EUV)
        self.assertEqual(tui.sunlight(25, 3, 0), tui.C_ACCENT)
        self.assertNotEqual(list(tui.banner_spans(20)), list(tui.banner_spans(25)))

    def test_compact_and_full(self):
        for width in (50, 79, 80, 120):
            out = tui.render_once(snapshot(), width=width)
            self.assertIn("SANDRUNES", out)
            self.assertEqual(tui.WORDMARK[0] in out, width >= 80)
            self.assertEqual("MACRO DIE" in out, width >= 80)
            self.assertTrue(all(len(line) <= width for line in out.splitlines()))

    def test_nodal_diagonal_and_morph(self):
        fields = [tui.chladni(22, 5, m, 10) for m in (1, 2, 3)]
        self.assertEqual(len({tuple(grid) for grid in fields}), 3)
        for grid in fields:
            self.assertTrue(all(len(row) == 22 for row in grid))
            self.assertTrue(all(0x2800 <= ord(ch) <= 0x28ff for ch in "".join(grid)))
            self.assertTrue(ord(grid[0][0]) & 1)
            self.assertTrue(ord(grid[-1][-1]) & 128)
        self.assertEqual(tui.chladni(22, 5, 2, 10, 1, 0), fields[0])
        self.assertEqual(tui.chladni(22, 5, 2, 10, 1, 1), fields[1])
        self.assertNotIn(tui.chladni(22, 5, 2, 10, 1, .5), fields)
        self.assertNotEqual(tui.chladni(22, 5, 1, 45), fields[0])

    def test_quadrant_specks_and_crests(self):
        rows = tui.dunes(26, 0)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(len(row) == 26 and set(row) <= set(tui.QUADRANTS) for row in rows))
        self.assertTrue(tui.QUADRANTS.index(rows[0][0]) & 1)
        self.assertNotEqual(rows[0], tui.dunes(26, 2)[0])
        self.assertNotEqual(rows[2], tui.dunes(26, 90)[2])

    def test_pin_bus(self):
        positions = []
        for frame in range(0, 28, 2):
            pins = [(y, x) for y, x, text, color in tui.inspection(80, 1, frame)
                    if color == tui.C_EUV and text in ("\u252c", "\u2534")]
            self.assertEqual(len(pins), 1)
            positions.extend(pins)
        self.assertEqual(len(set(positions)), 14)
        self.assertEqual(positions[0][1], positions[-1][1])

    def test_eighth_blocks_and_live_vram(self):
        for i in range(9):
            self.assertEqual(tui.progress_bar(i / 8, 1), tui.BLOCKS[i])
        self.assertEqual(tui.progress_bar(2, 4), "\u2588" * 4)
        line = tui.meters(snapshot(), 80)
        self.assertIn("99.5%", line)
        self.assertIn("VRAM", line)
        self.assertIn("25.0%", line)

    def test_palette_and_overrides(self):
        with mock.patch.dict(os.environ, COLORFGBG="0;15", SANDRUNE_THEME="light"):
            self.assertEqual(tui.parse_args([]).theme, "light")
            self.assertEqual(tui.parse_args(["--theme", "dark"]).theme, "dark")
            self.assertEqual(tui._palette("auto"), tui._palette("light"))
        light, dark = [tui.render_once(snapshot(), True, theme=t) for t in ("light", "dark")]
        self.assertNotEqual(light, dark)
        self.assertEqual(tui._ANSI_CSI_RE.sub("", light), tui._ANSI_CSI_RE.sub("", dark))

    def test_no_color(self):
        with mock.patch.dict(os.environ, NO_COLOR="1"):
            self.assertNotIn("\033", tui.render_once(snapshot(), use_color=True))

    def test_c_locale(self):
        env = dict(os.environ, LC_ALL="C", PYTHONUTF8="0")
        out = subprocess.check_output([sys.executable, SCRIPT, "--once"], env=env, timeout=15)
        self.assertTrue(out.isascii())
        self.assertIn(b"128x128", out)

    def test_safe_bottom_right_and_corners(self):
        win = _FakeCursesWindow(4, 20)
        tui.safe_addstr(win, 3, 19, "X")
        tui.safe_addstr(win, 3, 17, "ABC")
        self.assertEqual(win.writes, [(3, 17, "AB")])
        self.assertEqual(win.bottom_right_violations, 0)
        tui.draw_box(win, 0, 0, 3, 5)
        self.assertIn((0, 0, "\u250c\u2500\u2500\u2500\u2510"), win.writes)
        self.assertIn((2, 0, "\u2514\u2500\u2500\u2500\u2518"), win.writes)

    def test_keys_and_pause_clock(self):
        win = _FakeCursesWindow(24, 80, list(map(ord, "ppwwwq")))
        keys = []
        win.refresh = lambda: keys.extend(text for y, x, text in win.writes if y == 23)
        with (mock.patch.object(tui, "collect_snapshot", return_value=snapshot()),
              mock.patch.object(tui, "init_colors"), mock.patch.object(tui.curses, "curs_set"),
              mock.patch.object(tui.curses, "color_pair", return_value=0),
              mock.patch.object(tui.time, "monotonic", side_effect=itertools.count()),
              mock.patch.object(tui, "draw_dashboard", wraps=tui.draw_dashboard) as draw):
            tui.run_tui(win, None, 60)
        args = [call.kwargs for call in draw.call_args_list]
        self.assertEqual([a["phase"] for a in args[:3]], [1, 1, 2])
        self.assertEqual([a["wave_mode"] for a in args[-3:]], [2, 2, 2])
        self.assertIn("[p] pause", keys[0])
        self.assertIn("[p] resume", keys[1])

    def test_chat_sse_is_display_only(self):
        cm = tui.CodeModeState()
        events = [{"reasoning_content": "python"}, {"reasoning_content": "\nprint(1)"},
                  {"content": "Answer"}, {"content": " only"}]
        data = "".join("data: " + json.dumps({"choices": [{"delta": d}]}) + "\n\n" for d in events)
        with (mock.patch.object(tui.http.client, "HTTPConnection") as connection,
              mock.patch.object(tui, "run_code_recipe") as run):
            response = connection.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.readline.side_effect = io.BytesIO((data + "data: [DONE]\n").encode()).readline
            cm.chat.request("hello")
            body = json.loads(connection.return_value.request.call_args.args[2])
            self.assertTrue(body["stream"])
            self.assertEqual(body["messages"], [{"role": "user", "content": "hello"}])
            run.assert_not_called()
        thought, answer = cm.chat.ticker(60)
        self.assertIn("[THINK 02t]", thought)
        self.assertIn("print(1)", thought)
        self.assertEqual(answer, "[STREAM] Answer only")
        self.assertEqual(cm.result_lines, [])

    def test_ticker_draw_and_reported_tokens(self):
        cm = tui.CodeModeState(open=True)
        cm.chat.receive(io.BytesIO(
            b'data: {"choices":[{"delta":{"reasoning_content":"draft","content":"final"}}]}\n'
            b'data: {"usage":{"completion_tokens_details":{"reasoning_tokens":7}}}\n'
            b'data: [DONE]\n'))
        with mock.patch.object(tui.curses, "color_pair", return_value=0):
            for height, width in ((4, 20), (13, 51), (24, 80), (3, 120), (60, 200)):
                win = _FakeCursesWindow(height, width)
                tui.draw_code_mode_overlay(win, cm)
                self.assertEqual(win.bottom_right_violations + win.oob_violations, 0)
                if height >= 13:
                    lines = [line for _, _, line in win.writes]
                    self.assertIn("[THINK 07t] draft", lines)
                    self.assertIn("[STREAM] final", lines)

    def test_live_modes(self):
        snap = snapshot()
        cm = tui.CodeModeState()
        for roof, mode in ((None, 0), (98.99, 0), (99, 2), (99.89, 2), (99.9, 3)):
            snap.evolve.best_roof_pct = roof
            self.assertEqual(tui.live_wave_mode(snap, cm), mode)
        snap.evolve.best_roof_pct = None
        snap.units = [tui.ServiceUnit("local", "loaded", "active", "running")]
        self.assertEqual(tui.live_wave_mode(snap, cm), 1)
        snap.units.clear()
        cm.speech = mock.Mock(active_session_id=1)
        self.assertEqual(tui.live_wave_mode(snap, cm), 1)
        cm.speech.active_session_id = None
        cm.chat.busy = True
        cm.chat.thinking = "reason"
        self.assertEqual(tui.live_wave_mode(snap, cm), 2)
        cm.chat.answer = "answer"
        self.assertEqual(tui.live_wave_mode(snap, cm), 1)
        cm.chat.busy = False
        self.assertEqual(tui.live_wave_mode(snap, cm), 0)

    def test_dashboard_voice_shortcuts(self):
        snap = snapshot()
        snap.evolve.best_roof_pct = None
        for key in (ord("v"), 22):
            win = _FakeCursesWindow(24, 80, [key, ord("q"), ord("q")])
            speech = mock.Mock(text="", status="", active_session_id=None)
            speech.start.side_effect = lambda draft: setattr(speech, "active_session_id", 1)
            speech.stop.side_effect = lambda cancel: setattr(speech, "active_session_id", None)
            with (mock.patch.object(tui, "collect_snapshot", return_value=snap),
                  mock.patch.object(tui, "init_colors"), mock.patch.object(tui.curses, "curs_set"),
                  mock.patch.object(tui, "load_code_mode_manifest", return_value=(None, "")),
                  mock.patch.object(tui, "_load_dictation", return_value=speech),
                  mock.patch.object(tui, "_send_prompt") as send,
                  mock.patch.object(tui, "draw_code_mode_overlay"),
                  mock.patch.object(tui, "draw_dashboard") as draw):
                tui.run_tui(win, None, 60)
            self.assertEqual([call.kwargs["wave_mode"] for call in draw.call_args_list], [0, 1, 0])
            speech.start.assert_called_once_with("")
            speech.stop.assert_called_once_with(False)
            send.assert_not_called()

    def test_chat_disconnect(self):
        with self.assertRaisesRegex(ValueError, "ended"):
            tui.ChatStream().receive(io.BytesIO(b": ping\n\n"))

    def test_prompt_review(self):
        cm = tui.CodeModeState(editing=True)
        for key in b"12q/c":
            cm.prompt_key(key)
        self.assertEqual(cm.draft, "12q/c")
        cm.prompt_key(27)
        self.assertFalse(cm.editing)
        self.assertFalse(cm.chat.busy)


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
        output = bytearray()

        def resize(w, h):
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", h, w, 0, 0))

        def drain(seconds):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                if not select.select([master], [], [], max(0, deadline - time.monotonic()))[0]:
                    break
                output.extend(os.read(master, 65536))

        resize(80, 24)
        with subprocess.Popen([sys.executable, SCRIPT], stdin=slave, stdout=slave, stderr=slave, env=env) as proc:
            try:
                deadline = time.monotonic() + 12
                marker = b"[p] pause" if storm else b"SANDRUNES"
                while marker not in output and proc.poll() is None and time.monotonic() < deadline:
                    drain(.05)
                if storm:
                    self.assertIn(b"[p] pause", output)
                    for delay in (.2, .01, .01, .01):
                        for w, h in ((20, 4), (51, 13), (80, 24), (120, 3), (200, 60)):
                            resize(w, h)
                            proc.send_signal(signal.SIGWINCH)
                            drain(delay)
                    os.write(master, b"pwpq")
                deadline = time.monotonic() + 5
                while proc.poll() is None and time.monotonic() < deadline:
                    drain(.05)
                drain(.05)
                self.assertEqual(proc.poll(), 0, output[-512:])
            finally:
                if proc.poll() is None:
                    proc.kill()
        self.assertIn(b"SANDRUNES", output)
        self.assertNotIn(b"Traceback", output)
        self.assertNotIn(b"curses.error", output)
        return output

    def test_resize_storm(self):
        output = self.run_terminal(storm=True)
        self.assertIn(b"terminal too small", output)

    def test_empty_term(self):
        self.assertNotIn(b"\x1b", self.run_terminal(TERM=""))

    def test_no_color_tty(self):
        self.assertNotIn(b"\x1b", self.run_terminal(NO_COLOR="1"))

    def test_inspection_non_overlap_across_widths(self):
        for width in (50, 60, 79, 80, 100, 120):
            occupied = {}
            for y, x, text, _ in tui.inspection(width, 1, 3.0):
                self.assertGreaterEqual(x, 0)
                self.assertLessEqual(x + len(text), width, f"overflow at width={width}: y={y} x={x} {text!r}")
                row = occupied.setdefault(y, set())
                for col in range(x, x + len(text)):
                    self.assertNotIn(col, row, f"overlap at width={width} y={y} col={col} {text!r}")
                    row.add(col)

    def test_init_colors_themes_and_run_tui_theme_forwarding(self):
        for theme in ("light", "dark"):
            pairs = []
            with (mock.patch.object(tui, "HAS_CURSES", True),
                  mock.patch.object(tui.curses, "has_colors", return_value=True),
                  mock.patch.object(tui.curses, "start_color"),
                  mock.patch.object(tui.curses, "use_default_colors"),
                  mock.patch.object(tui.curses, "init_pair", side_effect=lambda p, fg, bg: pairs.append((p, fg, bg))),
                  mock.patch.object(tui.curses, "COLORS", 256, create=True),
                  mock.patch.object(tui.curses, "COLOR_PAIRS", 64, create=True)):
                tui.init_colors(theme)
            self.assertEqual([fg for _, fg, _ in pairs], list(tui._palette(theme, 256)))

        win = _FakeCursesWindow(24, 80, [ord("q")])
        with (mock.patch.object(tui, "collect_snapshot", return_value=snapshot()),
              mock.patch.object(tui, "init_colors") as init_c,
              mock.patch.object(tui.curses, "curs_set"),
              mock.patch.object(tui.curses, "color_pair", return_value=0)):
            tui.run_tui(win, None, 60, theme="light")
        init_c.assert_called_once_with("light")

    def test_chat_sse_malformed_shapes_safe(self):
        cm = tui.CodeModeState()
        payload = (
            b'data: null\n'
            b'data: []\n'
            b'data: "hello"\n'
            b'data: {"choices": ["bad"]}\n'
            b'data: {"choices": [{}]}\n'
            b'data: {"choices": [{"delta": {"content": "ok"}}]}\n'
            b'data: [DONE]\n'
        )
        cm.chat.receive(io.BytesIO(payload))
        self.assertEqual(cm.chat.answer, "ok")

    def test_cli_once_widths_and_light_theme(self):
        for width in (50, 79, 80):
            res = subprocess.run(
                [sys.executable, str(SCRIPT), "--once", "--theme", "light", "--width", str(width), "--no-color"],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertNotIn("Traceback", res.stdout + res.stderr)
            for ln in res.stdout.splitlines():
                self.assertLessEqual(len(ln), width, f"width={width}: {ln!r}")


if __name__ == "__main__":
    unittest.main()
