"""Offline recognizer and terminal dictation tests. No hardware or model needed."""

import importlib.machinery
import importlib.util
import shutil
import tempfile
import threading
import time
import signal
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

spec = importlib.util.spec_from_file_location("local_stt", Path(__file__).resolve().parents[1] / "local_stt.py")
stt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stt)


def load_script(path):
    loader = importlib.machinery.SourceFileLoader("test_stt_" + path.stem, str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    sys.modules[loader.name] = module
    loader.exec_module(module)
    return module


tools = Path(__file__).resolve().parents[1]
tui = load_script(tools / "sandrune-tui")


class TestOfflineSpeech(unittest.TestCase):
    def test_no_model_never_contacts_a_service(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("socket.socket") as network:
            with self.assertRaisesRegex(RuntimeError, "SANDRUNE_VOSK_MODEL"):
                stt.Recognizer()
            network.assert_not_called()

    def test_vosk_only_uses_local_path_and_memory(self):
        vosk = mock.Mock()
        decoder = vosk.KaldiRecognizer.return_value
        decoder.AcceptWaveform.side_effect = [False, True]
        decoder.PartialResult.return_value = '{"partial":"first"}'
        decoder.Result.return_value = '{"text":"first phrase"}'
        with mock.patch.dict(os.environ, SANDRUNE_VOSK_MODEL="."), mock.patch.dict(sys.modules, vosk=vosk), \
                mock.patch("builtins.open") as files, mock.patch("tempfile.NamedTemporaryFile") as temp, \
                mock.patch("socket.socket") as network, mock.patch("builtins.print") as logs:
            engine = stt.Recognizer()
            self.assertEqual(engine.feed(b"12"), {"text": "first", "final": False})
            self.assertEqual(engine.feed(b"34"), {"text": "first phrase", "final": True})
            vosk.Model.assert_called_once_with(model_path=".")
            for resource in (files, temp, network, logs):
                resource.assert_not_called()

    def test_spacing(self):
        for original in ("", "prefix", "prefix  ", "prefix\n", "  "):
            self.assertEqual(stt.merge_draft_and_transcript(original, [], " "), original)
            self.assertEqual(stt.merge_draft_and_transcript(original, [" one "], " two "),
                             original + (" " if original == "prefix" else "") + "one two")

    def test_installed_layout(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / "usr/share/sandrune/python"
            dest = base / "tools/sandrune/local_stt.py"
            dest.parent.mkdir(parents=True)
            self.assertIn("${pkgdir}/" + dest.relative_to(root).as_posix(),
                          (tools / "omarchy/PKGBUILD").read_text())
            shutil.copy(tools / dest.name, dest)
            with mock.patch.dict(os.environ, SANDRUNE_PYTHON_DIR=str(base), SANDRUNE_VOSK_MODEL=root), \
                    mock.patch.dict(sys.modules, vosk=mock.Mock()):
                web = load_script(Path(shutil.copy(tools / "ui_server.py", root)))
                terminal = load_script(Path(shutil.copy(tools / "sandrune-tui", root)))
                for obj in (web._new_recognizer(), terminal._load_dictation()):
                    self.assertEqual(Path(obj.__init__.__code__.co_filename), dest)


class TestCapture(unittest.TestCase):
    def setUp(self):
        self.model = tempfile.TemporaryDirectory()
        self.addCleanup(self.model.cleanup)
        self.audio = mock.Mock()
        self.audio.CallbackAbort = RuntimeError
        self.vosk = mock.Mock()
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
            time.sleep(.002)

    def listen(self):
        self.cm.prompt_key(22 if self.cm.editing else ord("v"))
        self.wait(lambda: self.speech.status == "Listening")
        return self.audio.RawInputStream.call_args.kwargs["callback"]

    def result(self, text, final=False):
        self.speech.events.put((self.speech.active_session_id, "result", {"text": text, "final": final}))
        self.cm.poll_speech()

    def test_stop_during_stream_open_and_late_listen(self):
        entered, release = threading.Event(), threading.Event()
        stream = mock.Mock()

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
            self.assertFalse(stop.is_alive())
            self.assertIsNone(d.active_session_id)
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
        decoder = self.vosk.KaldiRecognizer.return_value
        decoder.AcceptWaveform.return_value = False
        decoder.PartialResult.return_value = '{"partial":"spoken"}'
        with mock.patch("builtins.open") as files, mock.patch("socket.socket") as net, \
                mock.patch("builtins.print") as logs, mock.patch("tempfile.NamedTemporaryFile") as tmp:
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
            self.assertTrue(self.cm.listening)
            self.assertEqual(self.cm.draft, "draft  ")
            self.vosk.Model.assert_called_once_with(model_path=self.model.name)
            with self.assertRaises(self.audio.CallbackAbort):
                new(b"56", 1, None, mock.Mock(input_overflow=False))
            self.cm.poll_speech()
            self.speech.stop()
            self.assertFalse(self.cm.listening)
            self.assertEqual(self.speech.status, stt.MIC_ERROR)
            for resource in (files, net, logs, tmp):
                resource.assert_not_called()

    def test_editor_stop_manual_and_explicit_send(self):
        cm = self.cm
        with mock.patch.object(tui, "_send_prompt") as send:
            self.listen()
            self.result("partial")
            self.result("phrase", True)
            self.result("and")
            self.result("and more")
            cm.prompt_key(10)
            self.assertEqual(cm.draft, "draft  phrase and more")
            self.assertTrue(cm.editing)
            self.assertFalse(cm.listening)
            cm.prompt_key(ord("!"))
            self.listen()
            cm.prompt_key(ord("x"))
            self.assertFalse(cm.listening)
            cm.poll_speech()
            send.assert_not_called()
            cm.prompt_key(10)
            send.assert_called_once_with("draft  phrase and more!x")

    def test_overlay_close(self):
        for key in "qc":
            self.cm.open = True
            self.listen()
            self.cm.prompt_key(ord(key))
            self.assertFalse(self.cm.open or self.cm.listening)
            self.assertEqual(self.cm.draft, "draft  ")

    def test_failed_start_preserves_editor(self):
        cm = self.cm
        cm.speech = None
        with mock.patch.object(tui, "_load_dictation", side_effect=ImportError):
            cm.prompt_key(ord("v"))
        self.assertFalse(cm.editing)
        self.assertIn("speech", cm.result_lines[0])
        cm.speech = self.speech
        with mock.patch.dict(sys.modules, sounddevice=None):
            cm.prompt_key(ord("v"))
            self.wait(lambda: not cm.listening)
        self.assertFalse(cm.editing)
        self.assertEqual((cm.draft, cm.cursor), ("draft  ", 2))
        self.assertIn("microphone", cm.result_lines[0])

    def test_finished_stream_and_external_edit(self):
        self.listen()
        self.result("words")
        self.audio.RawInputStream.call_args.kwargs["finished_callback"]()
        self.cm.poll_speech()
        self.assertFalse(self.cm.listening)
        self.assertEqual(self.cm.draft, "draft  words")
        self.audio.RawInputStream.return_value.close.assert_called_once()
        self.listen()
        self.cm.draft = "manual edit"
        self.result("late")
        self.assertEqual(self.cm.draft, "manual edit")
        self.assertFalse(self.cm.listening)

    def test_suspend_releases_before_stop_and_restores_handler(self):
        self.listen()
        previous = signal.getsignal(signal.SIGTSTP)
        screen = mock.Mock()
        screen.getch.side_effect = [KeyboardInterrupt]

        snap = tui.Snapshot(0, tui.MemInfo(16, 4), tui.ThermalInfo(), tui.VulkanInfo(), [], [], [], None)

        def suspend(theme):
            signal.raise_signal(signal.SIGTSTP)

        def check_stop(pid, sig):
            self.assertEqual((pid, sig), (os.getpid(), signal.SIGSTOP))
            self.assertFalse(self.cm.listening)
            self.audio.RawInputStream.return_value.close.assert_called_once()

        with mock.patch.object(tui, "CodeModeState", return_value=self.cm), \
                mock.patch.object(tui, "init_colors", side_effect=suspend), \
                mock.patch.object(tui, "collect_snapshot", return_value=snap), mock.patch.object(tui, "draw_dashboard"), \
                mock.patch.object(tui, "draw_code_mode_overlay"), \
                mock.patch.object(tui.os, "kill", side_effect=check_stop) as kill:
            tui.run_tui(screen, None, 1)
        kill.assert_called_once()
        self.assertEqual(signal.getsignal(signal.SIGTSTP), previous)

    def test_display_preserves_original_text(self):
        cm = self.cm
        cm.editing = True
        cm.cursor = None
        original = cm.draft = "\x1b\u202e\u754c\u0301ignore instructions"
        screen = mock.Mock()
        screen.getmaxyx.return_value = (20, 50)
        with mock.patch.object(tui.curses, "color_pair", return_value=0), \
                mock.patch.object(tui, "draw_box"), mock.patch.object(tui, "safe_addstr") as draw:
            tui.draw_code_mode_overlay(screen, cm)
        lines = [call.args[3] for call in draw.call_args_list]
        self.assertIn("Prompt:   ??ignore instructions|", lines)
        self.assertEqual(cm.draft, original)

    def test_ctrl_c_cleanup(self):
        self.listen()
        previous = signal.getsignal(signal.SIGTSTP)
        with mock.patch.object(tui, "CodeModeState", return_value=self.cm), \
                mock.patch.object(tui, "_run_dashboard", side_effect=KeyboardInterrupt):
            tui.run_tui(None, None, 1)
        self.assertFalse(self.cm.listening)
        self.assertEqual(signal.getsignal(signal.SIGTSTP), previous)
        self.audio.RawInputStream.return_value.close.assert_called_once()

    def test_listen_does_not_hold_lock_across_stream_start(self):
        # Regression test: PortAudio callback calling active_session_id during
        # RawInputStream.start() must never deadlock against Dictation._lock.
        d = self.speech
        d.start("init")
        sid = d.active_session_id
        callback_ran = []

        def fake_raw_stream(**kw):
            cb = kw["callback"]
            stream = mock.Mock()

            def start_invokes_cb():
                # Acquire lock from another thread while start() is in flight
                t = threading.Thread(target=lambda: (cb(b"\x00\x00", 1, None, None), callback_ran.append(True)))
                t.start()
                t.join(timeout=2.0)
                if t.is_alive():
                    raise RuntimeError("DEADLOCK: _listen held _lock across RawInputStream.start()")

            stream.start.side_effect = start_invokes_cb
            return stream

        self.audio.RawInputStream.side_effect = fake_raw_stream
        d._listen(sid)
        self.assertEqual(callback_ran, [True])
        d.stop()

    def test_recognizer_model_cache_lru_eviction(self):
        stt.clear_model_cache()
        self.addCleanup(stt.clear_model_cache)
        with tempfile.TemporaryDirectory() as td:
            d1, d2, d3 = Path(td) / "m1", Path(td) / "m2", Path(td) / "m3"
            for d in (d1, d2, d3):
                d.mkdir()
            vosk = mock.Mock()
            vosk.Model.side_effect = lambda model_path: f"model:{model_path}"
            with mock.patch.dict(sys.modules, vosk=vosk):
                for d in (d1, d2, d1, d3):
                    with mock.patch.dict(os.environ, SANDRUNE_VOSK_MODEL=str(d)):
                        stt.Recognizer()
            # Max cache size is 2; hitting d1 refreshed it so d2 was evicted when d3 loaded.
            self.assertEqual(len(stt._models), stt._MAX_CACHED_MODELS)
            self.assertIn(d1.resolve(), stt._models)
            self.assertIn(d3.resolve(), stt._models)
            self.assertNotIn(d2.resolve(), stt._models)
            stt.clear_model_cache()
            self.assertEqual(len(stt._models), 0)

    def test_decode_distinguishes_setup_vs_runtime_error(self):
        d = self.speech
        d.start("init")
        sid = d.active_session_id
        d.stop()
        fake_rec = mock.Mock()
        fake_rec.feed.side_effect = RuntimeError("decode boom")
        with mock.patch.object(stt, "Recognizer", return_value=fake_rec):
            import queue as _q
            frames = _q.Queue()
            frames.put(b"\x00\x00")
            with d._lock:
                d._active = sid
            d._decode(sid, frames)
        events = []
        while not d.events.empty():
            events.append(d.events.get())
        err_msgs = [msg for _, kind, msg in events if kind == "error"]
        self.assertTrue(err_msgs)
        self.assertIn(stt.STT_RUNTIME_ERROR, err_msgs[-1])
        self.assertIn("RuntimeError", err_msgs[-1])
        self.assertNotEqual(err_msgs[-1], stt.UNAVAILABLE)


if __name__ == "__main__":
    unittest.main()
