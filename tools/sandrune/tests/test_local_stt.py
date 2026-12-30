"""Offline recognizer and terminal dictation tests. No hardware or model needed."""

from __future__ import annotations

import os
import queue
import shutil
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
import local_stt as stt  # noqa: E402

tui = _ts.load_cli_module("test_stt_sandrune_tui", "sandrune-tui")


def _load_copy(path: Path):
    import importlib.machinery
    import importlib.util
    loader = importlib.machinery.SourceFileLoader("test_stt_" + path.stem, str(path))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    sys.modules[loader.name] = mod
    loader.exec_module(mod)
    return mod


class TestOfflineSpeech(unittest.TestCase):
    def test_no_model_vosk_memory_spacing_and_layout(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("socket.socket") as net:
            with self.assertRaisesRegex(RuntimeError, "SANDRUNE_VOSK_MODEL"):
                stt.Recognizer()
            net.assert_not_called()

        vosk = mock.Mock()
        dec = vosk.KaldiRecognizer.return_value
        dec.AcceptWaveform.side_effect = [False, True]
        dec.PartialResult.return_value = '{"partial":"first"}'
        dec.Result.return_value = '{"text":"first phrase"}'
        with (mock.patch.dict(os.environ, SANDRUNE_VOSK_MODEL="."), mock.patch.dict(sys.modules, vosk=vosk),
              mock.patch("builtins.open") as files, mock.patch("tempfile.NamedTemporaryFile") as tmp,
              mock.patch("socket.socket") as net, mock.patch("builtins.print") as logs):
            eng = stt.Recognizer()
            self.assertEqual(eng.feed(b"12"), {"text": "first", "final": False})
            self.assertEqual(eng.feed(b"34"), {"text": "first phrase", "final": True})
            vosk.Model.assert_called_once_with(model_path=".")
            for res in (files, tmp, net, logs):
                res.assert_not_called()

        for orig in ("", "prefix", "prefix  ", "prefix\n", "  "):
            self.assertEqual(stt.merge_draft_and_transcript(orig, [], " "), orig)
            self.assertEqual(stt.merge_draft_and_transcript(orig, [" one "], " two "), orig + (" " if orig == "prefix" else "") + "one two")

        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / "usr/share/sandrune/python"
            dest = base / "tools/sandrune/local_stt.py"
            dest.parent.mkdir(parents=True)
            self.assertIn("${pkgdir}/" + dest.relative_to(root).as_posix(), (_ts.SANDRUNE_DIR / "omarchy/PKGBUILD").read_text())
            shutil.copy(_ts.SANDRUNE_DIR / dest.name, dest)
            with mock.patch.dict(os.environ, SANDRUNE_PYTHON_DIR=str(base), SANDRUNE_VOSK_MODEL=root), mock.patch.dict(sys.modules, vosk=mock.Mock()):
                web = _load_copy(Path(shutil.copy(_ts.SANDRUNE_DIR / "ui_server.py", root)))
                term = _load_copy(Path(shutil.copy(_ts.SANDRUNE_DIR / "sandrune-tui", root)))
                for obj in (web._new_recognizer(), term._load_dictation()):
                    self.assertEqual(Path(obj.__init__.__code__.co_filename), dest)


class TestCapture(unittest.TestCase):
    def setUp(self):
        self.model = tempfile.TemporaryDirectory()
        self.addCleanup(self.model.cleanup)
        self.audio, self.vosk = mock.Mock(), mock.Mock()
        self.audio.CallbackAbort = RuntimeError
        for patch in (mock.patch.dict(sys.modules, vosk=self.vosk, sounddevice=self.audio),
                      mock.patch.dict(os.environ, SANDRUNE_VOSK_MODEL=self.model.name)):
            patch.start()
            self.addCleanup(patch.stop)
        self.speech = stt.Dictation()
        self.addCleanup(self.speech.stop)
        self.cm = tui.CodeModeState(open=True, speech=self.speech, draft="draft  ", cursor=2)

    def wait(self, predicate):
        deadline = time.monotonic() + 2
        while not predicate():
            self.cm.poll_speech()
            if time.monotonic() > deadline:
                self.fail(self.speech.status)
            time.sleep(0.002)

    def wait_for(self, predicate, timeout=2):
        # unlike wait(), never drives poll_speech(): for states the UI must not observe yet
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                self.fail("condition not reached")
            time.sleep(0.002)

    def drain_events(self):
        out = []
        while True:
            try:
                out.append(self.speech.events.get_nowait())
            except queue.Empty:
                return out

    def listen(self):
        self.cm.prompt_key(22 if self.cm.editing else ord("v"))
        self.wait(lambda: self.speech.status == "Listening")
        return self.audio.RawInputStream.call_args.kwargs["callback"]

    def result(self, text, final=False):
        self.speech.events.put((self.speech.active_session_id, "result", {"text": text, "final": final}))
        self.cm.poll_speech()

    def test_stop_during_stream_open_and_late_listen(self):
        entered, release, stream = threading.Event(), threading.Event(), mock.Mock()

        def opening(**kwargs):
            entered.set()
            release.wait(2)
            return stream

        self.audio.RawInputStream.side_effect = opening
        d = self.speech
        d.start("draft")
        sid = d.active_session_id
        worker = threading.Thread(target=d._listen, args=(sid,))
        worker.start()
        self.assertTrue(entered.wait(2))
        stop = threading.Thread(target=d.stop)
        stop.start()
        try:
            stop.join(2)
            self.assertTrue(not stop.is_alive() and d.active_session_id is None)
        finally:
            release.set()
            worker.join(2)
            stop.join(2)
        self.assertFalse(worker.is_alive() or stop.is_alive())
        d._listen(sid)
        self.audio.RawInputStream.assert_called_once()
        stream.close.assert_called_once()
        self.assertIsNone(d.stream)

    def test_pcm_overflow_restart_and_device_error(self):
        dec = self.vosk.KaldiRecognizer.return_value
        dec.AcceptWaveform.return_value = False
        dec.PartialResult.return_value = '{"partial":"spoken"}'
        with mock.patch("builtins.open") as files, mock.patch("socket.socket") as net, mock.patch("builtins.print") as logs, mock.patch("tempfile.NamedTemporaryFile") as tmp:
            old = self.listen()
            sid = self.speech.active_session_id
            old(b"12", 1, None, mock.Mock(input_overflow=True))
            self.wait(lambda: self.cm.draft == "draft  spoken")
            self.cm.prompt_key(27)
            self.assertEqual((self.cm.draft, self.cm.cursor), ("draft  ", 2))
            new = self.listen()
            with self.assertRaises(self.audio.CallbackAbort):
                old(b"34", 1, None, None)
            self.speech.events.put((sid, "error", "late"))
            self.speech.events.put((sid, "result", {"text": "late", "final": True}))
            self.cm.poll_speech()
            self.assertTrue(self.cm.listening and self.cm.draft == "draft  ")
            self.vosk.Model.assert_called_once_with(model_path=self.model.name)
            with self.assertRaises(self.audio.CallbackAbort):
                new(b"56", 1, None, mock.Mock(input_overflow=False))
            self.cm.poll_speech()
            self.speech.stop()
            self.assertTrue(not self.cm.listening and self.speech.status == stt.MIC_ERROR)
            for res in (files, net, logs, tmp):
                res.assert_not_called()

    def test_editor_overlay_failure_and_finished_stream(self):
        cm = self.cm
        with mock.patch.object(tui, "_send_prompt") as send:
            self.listen()
            self.result("partial")
            self.result("phrase", True)
            self.result("and")
            self.result("and more")
            cm.prompt_key(10)
            self.assertEqual((cm.draft, cm.editing, cm.listening), ("draft  phrase and more", True, False))
            cm.prompt_key(ord("!"))
            self.listen()
            cm.prompt_key(ord("x"))
            self.assertFalse(cm.listening)
            cm.poll_speech()
            send.assert_not_called()
            cm.prompt_key(10)
            send.assert_called_once_with("draft  phrase and more!x")

        cm.draft, cm.cursor, cm.editing = "draft  ", 2, False
        for key in "qc":
            cm.open = True
            self.listen()
            cm.prompt_key(ord(key))
            self.assertTrue(not (cm.open or cm.listening) and cm.draft == "draft  ")

        self.audio.RawInputStream.return_value.close.reset_mock()
        cm.open = True
        self.listen()
        self.result("words")
        self.audio.RawInputStream.call_args.kwargs["finished_callback"]()
        cm.poll_speech()
        self.assertTrue(not cm.listening and cm.draft == "draft  words")
        self.audio.RawInputStream.return_value.close.assert_called_once()
        self.listen()
        cm.draft = "manual edit"
        self.result("late")
        self.assertTrue(cm.draft == "manual edit" and not cm.listening)

    def test_failed_start_preserves_editor(self):
        cm = self.cm
        cm.speech = None
        with mock.patch.object(tui, "_load_dictation", side_effect=ImportError):
            cm.prompt_key(ord("v"))
        self.assertTrue(not cm.editing and "speech" in cm.result_lines[0])
        cm.speech = self.speech
        with mock.patch.dict(sys.modules, sounddevice=None):
            cm.prompt_key(ord("v"))
            self.wait(lambda: not cm.listening)
        self.assertTrue(not cm.editing and (cm.draft, cm.cursor) == ("draft  ", 2) and "microphone" in cm.result_lines[0])

    def test_suspend_display_ctrl_c_deadlock_cache_and_errors(self):
        self.listen()
        prev = signal.getsignal(signal.SIGTSTP)
        screen = mock.Mock()
        screen.getch.side_effect = [KeyboardInterrupt]
        snap = tui.Snapshot(0, tui.MemInfo(16, 4), tui.ThermalInfo(), tui.VulkanInfo(), [], [], [], None)

        def check_stop(pid, sig):
            self.assertEqual((pid, sig), (os.getpid(), signal.SIGSTOP))
            self.assertFalse(self.cm.listening)
            self.audio.RawInputStream.return_value.close.assert_called_once()

        with (mock.patch.object(tui, "CodeModeState", return_value=self.cm),
              mock.patch.object(tui, "init_colors", side_effect=lambda theme: signal.raise_signal(signal.SIGTSTP)),
              mock.patch.object(tui, "collect_snapshot", return_value=snap),
              mock.patch.object(tui, "draw_dashboard"), mock.patch.object(tui, "draw_code_mode_overlay"),
              mock.patch.object(tui.os, "kill", side_effect=check_stop) as kill):
            tui.run_tui(screen, None, 1)
        kill.assert_called_once()
        self.assertEqual(signal.getsignal(signal.SIGTSTP), prev)

        cm = self.cm
        cm.editing, cm.cursor = True, None
        orig = cm.draft = "\x1b\u202e\u754c\u0301ignore instructions"
        screen.getmaxyx.return_value = (20, 50)
        with mock.patch.object(tui.curses, "color_pair", return_value=0), mock.patch.object(tui, "draw_box"), mock.patch.object(tui, "safe_addstr") as draw:
            tui.draw_code_mode_overlay(screen, cm)
        self.assertTrue("Prompt:   ??ignore instructions|" in [c.args[3] for c in draw.call_args_list] and cm.draft == orig)

        self.audio.RawInputStream.return_value.close.reset_mock()
        cm.editing = False
        self.listen()
        with mock.patch.object(tui, "CodeModeState", return_value=cm), mock.patch.object(tui, "_run_dashboard", side_effect=KeyboardInterrupt):
            tui.run_tui(None, None, 1)
        self.assertTrue(not cm.listening and signal.getsignal(signal.SIGTSTP) == prev)
        self.audio.RawInputStream.return_value.close.assert_called_once()

        d = self.speech
        d.start("init")
        sid = d.active_session_id
        callback_ran = []

        def fake_raw_stream(**kw):
            cb, stream = kw["callback"], mock.Mock()

            def start_cb():
                t = threading.Thread(target=lambda: (cb(b"\x00\x00", 1, None, None), callback_ran.append(True)))
                t.start()
                t.join(timeout=2.0)
                if t.is_alive():
                    raise RuntimeError("DEADLOCK: _listen held _lock across RawInputStream.start()")

            stream.start.side_effect = start_cb
            return stream

        self.audio.RawInputStream.side_effect = fake_raw_stream
        d._listen(sid)
        self.assertEqual(callback_ran, [True])
        d.stop()

        stt.clear_model_cache()
        self.addCleanup(stt.clear_model_cache)
        with tempfile.TemporaryDirectory() as td:
            d1, d2, d3 = Path(td) / "m1", Path(td) / "m2", Path(td) / "m3"
            for folder in (d1, d2, d3):
                folder.mkdir()
            vosk = mock.Mock()
            vosk.Model.side_effect = lambda model_path: f"model:{model_path}"
            with mock.patch.dict(sys.modules, vosk=vosk):
                for folder in (d1, d2, d1, d3):
                    with mock.patch.dict(os.environ, SANDRUNE_VOSK_MODEL=str(folder)):
                        stt.Recognizer()
            self.assertTrue(len(stt._models) == stt._MAX_CACHED_MODELS and d1.resolve() in stt._models and d3.resolve() in stt._models and d2.resolve() not in stt._models)
            stt.clear_model_cache()
            self.assertEqual(len(stt._models), 0)

        d.start("init")
        sid = d.active_session_id
        d.stop()
        fake_rec = mock.Mock()
        fake_rec.feed.side_effect = RuntimeError("decode boom")
        with mock.patch.object(stt, "Recognizer", return_value=fake_rec):
            frames = queue.Queue()
            frames.put(b"\x00\x00")
            with d._lock:
                d._active = sid
            d._decode(sid, frames)
        err_msgs = []
        while not d.events.empty():
            _, kind, msg = d.events.get()
            if kind == "error":
                err_msgs.append(msg)
        self.assertTrue(err_msgs and stt.STT_RUNTIME_ERROR in err_msgs[-1] and "RuntimeError" in err_msgs[-1] and err_msgs[-1] != stt.UNAVAILABLE)

    def test_stop_joins_decode_worker(self):
        d = self.speech
        d.start("draft")
        worker = d._worker
        self.assertIsInstance(worker, threading.Thread)
        self.assertTrue(worker.is_alive())
        self.wait_for(lambda: d.events.qsize() >= 1)  # "ready" is queued, the UI has not polled yet
        d.stop()
        self.assertIsNone(d._worker)
        self.assertFalse(worker.is_alive())
        self.assertIsNone(d.active_session_id)
        self.assertEqual(self.drain_events(), [])

    def test_stop_join_does_not_deadlock(self):
        # _decode re-takes self._lock (active_session_id) right after feed(); a stop() that joined
        # while holding the lock would stall for the whole join timeout and emit the warning.
        d = self.speech
        in_feed, release = threading.Event(), threading.Event()
        dec = self.vosk.KaldiRecognizer.return_value

        def feed(pcm):
            in_feed.set()
            release.wait(2)
            return False

        dec.AcceptWaveform.side_effect = feed
        dec.PartialResult.return_value = '{"partial":"word"}'
        d.start("draft")
        worker = d._worker
        d.frames.put(b"\x00\x00")
        self.assertTrue(in_feed.wait(2))
        stopper = threading.Thread(target=d.stop)
        stopper.start()
        self.wait_for(lambda: d.active_session_id is None)  # stop() retired the session and is joining
        release.set()
        stopper.join(3)
        self.assertFalse(stopper.is_alive() or worker.is_alive())
        self.assertEqual(self.drain_events(), [])

    def test_stop_bounds_join_and_warns_when_model_load_hangs(self):
        d = self.speech
        entered, release = threading.Event(), threading.Event()

        def hanging_recognizer():
            entered.set()
            release.wait(4)
            raise RuntimeError("model loaded too late")

        with mock.patch.object(stt, "Recognizer", side_effect=hanging_recognizer):
            d.start("draft")
            sid, worker = d.active_session_id, d._worker
            self.assertTrue(entered.wait(2))
            started = time.monotonic()
            d.stop()
            self.assertLess(time.monotonic() - started, 3.5)
            release.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        events = self.drain_events()
        self.assertEqual(events[0], (sid, "warn", "decode worker did not stop within 2.0s"))
        # the late failure of the retired session is reported, but never delivered to the UI
        self.assertEqual(events[1][:2], (sid, "error"))
        self.assertEqual((d.active_session_id, d._worker, d.status), (None, None, ""))

    def test_rapid_start_stop_bounds_workers(self):
        # Protocol B: 100 rapid start/stop cycles leak no decode thread and no retired-session event.
        d = self.speech
        baseline = threading.active_count()
        workers, peak = [], baseline
        for i in range(100):
            d.start(f"loop {i}")
            workers.append(d._worker)
            peak = max(peak, threading.active_count())
            d.stop()
        self.assertLessEqual(peak, baseline + 2)
        self.assertTrue(all(not w.is_alive() for w in workers))
        self.assertIsNone(d._worker)
        self.assertLessEqual(d.events.qsize(), 2)
        self.assertEqual((d.text, d.active_session_id, d.status), ("loop 99", None, ""))

    def test_stale_ready_after_stop_is_dropped(self):
        d = self.speech
        d.start("stale")
        stale_sid = d.active_session_id
        self.wait_for(lambda: d.events.qsize() >= 1)  # "ready" is queued, the UI never polled
        d.stop()
        self.assertEqual(self.drain_events(), [])
        d.poll()
        self.audio.RawInputStream.assert_not_called()
        # a session started afterwards still gets its own ready delivered
        self.listen()
        self.audio.RawInputStream.assert_called_once()
        # active-session "warn" string events must not crash poll()
        d.events.put((d.active_session_id, "warn", "transient stream warning"))
        d.poll()
        self.assertEqual(d.status, "Listening")
        with mock.patch.object(d, "_listen", wraps=d._listen) as listen:
            d.events.put((stale_sid, "ready", None))
            d.poll()
            listen.assert_not_called()

    def test_decode_runtime_error_surfaces_from_worker_thread(self):
        # threaded variant of the inline _decode() check above: the worker reports the failure
        # through events on its own and stop() has nothing left to join.
        d = self.speech
        fake_rec = mock.Mock()
        fake_rec.feed.side_effect = RuntimeError("decode boom")
        with mock.patch.object(stt, "Recognizer", return_value=fake_rec):
            d.start("init")
            sid, worker = d.active_session_id, d._worker
            d.frames.put(b"\x00\x00")
            self.wait_for(lambda: d.events.qsize() >= 2)
        events = self.drain_events()
        self.assertEqual([(s, k) for s, k, _ in events], [(sid, "ready"), (sid, "error")])
        self.assertTrue(stt.STT_RUNTIME_ERROR in events[1][2] and "RuntimeError" in events[1][2] and events[1][2] != stt.UNAVAILABLE)
        worker.join(2)
        self.assertFalse(worker.is_alive())
        d.stop()
        self.assertIsNone(d._worker)


if __name__ == "__main__":
    unittest.main()
