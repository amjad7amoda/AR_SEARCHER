from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import perf_counter

import cv2
from PySide6.QtCore import QThread
from PySide6.QtGui import QImage

from wordsearch import GridTracker, WordOverlay, load_words, use_backend
from wordsearch.preprocessing.video_source import VideoSource
from .diagnostics import Diagnostics, Recorder

IMAGES = sorted(VideoSource.IMAGE_EXTENSIONS)
VIDEOS = ".mp4 .avi .mov .mkv .webm .m4v .mpg .mpeg".split()


def media_path(name, extensions):
    path = Path(name)
    if not path.is_file() or path.suffix.lower() not in extensions:
        raise ValueError(f"Choose an existing file ({', '.join(extensions)}).")
    return path


def read_words(path=None, text=""):
    if path is not None:
        file = media_path(path, [".txt"])
        if file.stat().st_size > 1024 * 1024:
            raise ValueError("Choose a word list under 1 MB.")
        text = file.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    for i, line in enumerate(lines, 1):
        word = line.strip()
        if word and not (word.isascii() and word.isalpha()):
            raise ValueError(f"Line {i}: use English letters A–Z only, one word per line.")
    return load_words(lines)


@dataclass(frozen=True)
class Session:
    source: Path | int
    words: list[str]
    backend: str
    free: bool = False


@dataclass
class View:
    image: QImage
    state: str
    grid: str
    fps: float
    statuses: tuple
    reason: str
    diagnostics: Diagnostics


class Worker(QThread):
    """Own capture in this thread. Publish only the latest complete frame."""

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.stop = Event()
        self.paused = Event()
        self.next_path = Event()
        self.latest = None
        self.error = ""

    def run(self):
        try:
            with use_backend(self.session.backend):
                stream = VideoSource(self.session.source)
                try:
                    self.process(stream)
                finally:
                    stream.release()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__

    def process(self, stream):
        tracker = GridTracker(self.session.words, self.session.free)
        overlay = WordOverlay()
        recorder = Recorder(stream)
        still = stream.source_type == "image"
        video = stream.source_type == "video"
        rate = stream.cap.get(cv2.CAP_PROP_FPS) if video else 0
        interval = 1 / rate if 0 < rate <= 240 else 0
        count = 0
        average = None
        while not self.stop.is_set():
            if self.paused.is_set():
                self.stop.wait(0.03)
                continue
            start = perf_counter()
            if not still or count == 0:
                ok, frame = stream.read()
                if not ok or frame is None:
                    if video and count:
                        return
                    raise ValueError("Cannot read the source. Check the file or camera index.")
                if self.session.source == 0:
                    frame = cv2.flip(frame, 1)
            if self.stop.is_set():
                return
            read_ms = (perf_counter() - start) * 1000
            metrics = tracker.step(frame)
            if self.next_path.is_set():
                self.next_path.clear()
                overlay.next_path()
            rendering = perf_counter()
            output = overlay.draw(
                frame, tracker, metrics["ms"],
                mirror=(stream.source_type == "camera"),
            )
            render_ms = (perf_counter() - rendering) * 1000
            diagnostics = recorder.snapshot(frame, tracker, metrics, read_ms, render_ms)
            height, width = output.shape[:2]
            image = QImage(output.data, width, height, output.strides[0],
                           QImage.Format.Format_BGR888).copy()
            elapsed = max(perf_counter() - start, interval, 0.0001)
            average = elapsed if average is None else average * .85 + elapsed * .15
            grid = f"{tracker.rows} × {tracker.cols}" if tracker.rows else "—"
            results = tracker.results or {}
            statuses = tuple(results.get(w, {}).get("status") for w in self.session.words)
            self.latest = View(image, tracker.state.value, grid, 1 / average,
                               statuses, tracker.reason, diagnostics)
            count += 1
            if still and count >= 12:
                if not tracker.free:
                    return
                self.stop.wait(0.1)  # free mode: stay alive so "Next path" works
            if interval:
                self.stop.wait(max(0, interval - (perf_counter() - start)))
