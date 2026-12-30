"""Offline, in-memory 16 kHz mono PCM dictation for the GUI and terminal."""

from collections import OrderedDict
import json
import os
from pathlib import Path
import queue
import threading

UNAVAILABLE = "Install vosk and set SANDRUNE_VOSK_MODEL to an unpacked local model."
STT_RUNTIME_ERROR = "Offline speech decoder encountered a runtime error."
MIC_ERROR = "Check the local microphone and install sounddevice."


def merge_draft_and_transcript(original, finalized, interim):
    tail = " ".join(part.strip() for part in [*finalized, interim] if part.strip())
    sep = " " if tail and original and not original[-1].isspace() else ""
    return original + sep + tail


_MAX_CACHED_MODELS = 2
_models = OrderedDict()
_model_lock = threading.Lock()


def clear_model_cache():
    with _model_lock:
        _models.clear()


class Recognizer:
    def __init__(self):
        # Never use language/name constructors, which can fetch models.
        path = os.environ.get("SANDRUNE_VOSK_MODEL")
        if not path or not Path(path).is_dir():
            raise RuntimeError(UNAVAILABLE)
        import vosk
        model_dir = Path(path).resolve()
        with _model_lock:
            if model_dir in _models:
                _models.move_to_end(model_dir)
            else:
                vosk.SetLogLevel(-1)
                _models[model_dir] = vosk.Model(model_path=path)
                while len(_models) > _MAX_CACHED_MODELS:
                    _models.popitem(last=False)
            self.model = _models[model_dir]
        self.decoder = vosk.KaldiRecognizer(self.model, 16000)

    def feed(self, pcm):
        final = bool(self.decoder.AcceptWaveform(pcm))
        raw = self.decoder.Result() if final else self.decoder.PartialResult()
        return {"final": final, "text": json.loads(raw)["text" if final else "partial"]}


class Dictation:
    """Only the UI thread modifies drafts. Each worker owns one input queue."""

    def __init__(self):
        self._lock = threading.Lock()
        self.session_id = 0
        self._active = None
        self._worker: threading.Thread | None = None
        self.stream = None
        self.events = queue.SimpleQueue()
        self._status = ""
        self.text = ""

    @property
    def active_session_id(self):
        with self._lock:
            return self._active

    @property
    def status(self):
        with self._lock:
            return self._status

    def _close_stream(self, stream, sid, warn_label=None):
        try:
            try:
                stream.abort()
            finally:
                stream.close()
        except Exception as exc:  # noqa: silent-swallow
            if warn_label:
                self.events.put((sid, "warn", f"{warn_label}: {exc}"))
            else:
                with self._lock:
                    if self.session_id == sid:
                        self._status = MIC_ERROR

    def start(self, draft):
        self.stop()
        frames = queue.Queue(maxsize=32)
        with self._lock:
            self.session_id += 1
            sid = self._active = self.session_id
            self.original = self.text = draft
            self.finalized = []
            self._status = "Loading offline model..."
            self.frames = frames
            worker = self._worker = threading.Thread(target=self._decode, args=(sid, frames), daemon=True)
        try:
            worker.start()
        except Exception:  # noqa: silent-swallow
            self.stop(sid=sid, error=UNAVAILABLE)
            raise

    def _decode(self, sid, frames):
        # stop() may retire the session before this thread runs: skip the model load entirely.
        if sid != self.active_session_id:
            return
        try:
            recognizer = Recognizer()
        except Exception:  # noqa: silent-swallow
            self.events.put((sid, "error", UNAVAILABLE))
            return
        if sid != self.active_session_id:
            return
        self.events.put((sid, "ready", None))
        while sid == self.active_session_id:
            try:
                pcm = frames.get(timeout=0.2)
            except queue.Empty:
                continue
            if pcm is None:  # stop() sentinel: leave now instead of after the poll timeout
                return
            try:
                res = recognizer.feed(pcm)
            except Exception as exc:  # noqa: silent-swallow
                self.events.put((sid, "error", f"{STT_RUNTIME_ERROR} ({type(exc).__name__})"))
                return
            self.events.put((sid, "result", res))

    def _listen(self, sid):
        import sounddevice

        def capture(data, count, timing, status):
            if sid != self.active_session_id:
                raise sounddevice.CallbackAbort
            try:
                if status and not getattr(status, "input_overflow", False):
                    raise queue.Full
                frames.put_nowait(bytes(data))
            except queue.Full:
                self.events.put((sid, "error", MIC_ERROR))
                raise sounddevice.CallbackAbort

        with self._lock:
            if sid != self._active or self.stream is not None:
                return
            frames = self.frames
        # Construct and start PortAudio outside self._lock to avoid deadlocks.
        stream = sounddevice.RawInputStream(
            samplerate=16000, channels=1, dtype="int16", blocksize=1600, callback=capture,
            finished_callback=lambda: self.events.put((sid, "error", MIC_ERROR)),
        )
        try:
            stream.start()
        except Exception:  # noqa: silent-swallow
            try:
                stream.close()
            except (OSError, RuntimeError) as close_exc:
                self.events.put((sid, "warn", f"stream.close after start failure: {close_exc}"))
            raise
        discard = False
        with self._lock:
            if sid != self._active or self.stream is not None:
                discard = True
            else:
                self.stream = stream
                self._status = "Listening"
        if discard:
            self._close_stream(stream, sid, warn_label="discarded stream cleanup failed")

    def poll(self):
        while not self.events.empty():
            sid, kind, value = self.events.get_nowait()
            if sid != self.active_session_id:
                continue
            if kind == "ready":
                try:
                    self._listen(sid)
                except Exception:  # noqa: silent-swallow
                    self.stop(sid=sid, error=MIC_ERROR)
            elif kind == "error":
                self.stop(sid=sid, error=value)
            elif kind == "warn":
                continue
            else:
                with self._lock:
                    if sid != self._active:
                        continue
                    interim = value["text"]
                    if value["final"]:
                        self.finalized.append(interim)
                        interim = ""
                    self.text = merge_draft_and_transcript(self.original, self.finalized, interim)

    def stop(self, cancel=False, *, sid=None, error=""):
        with self._lock:
            if self._active is None or (sid is not None and sid != self._active):
                return
            if cancel:
                self.text = self.original
            sid, self._active = self._active, None
            self._status = error
            frames, self.frames = self.frames, None
            stream, self.stream = self.stream, None
            worker, self._worker = self._worker, None
        if frames is not None:
            try:
                frames.put_nowait(None)
            except queue.Full:  # not blocked in get(); it exits on its next session check
                pass
        # PortAudio may wait for an in-flight callback; never hold its lock here.
        if stream is not None:
            self._close_stream(stream, sid)
        # _decode takes self._lock through active_session_id, so joining under it would deadlock.
        # is_alive() is False for a thread whose start() failed, which join() would reject.
        if worker is not None and worker is not threading.current_thread() and worker.is_alive():
            worker.join(timeout=2.0)
        # Bound the retired session's events, but never those of a session that started meanwhile.
        kept = []
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            if event[0] == self.active_session_id:
                kept.append(event)
        for event in kept:
            self.events.put(event)
        if worker is not None and worker is not threading.current_thread() and worker.is_alive():
            self.events.put((sid, "warn", "decode worker did not stop within 2.0s"))
