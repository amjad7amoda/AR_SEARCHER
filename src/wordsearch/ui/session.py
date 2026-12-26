from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from threading import Event
from time import perf_counter

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from wordsearch import (ArabicGridTracker, GridTracker, WordOverlay, load_arabic_words,
                        load_words, use_backend)
from wordsearch.preprocessing.video_source import VideoSource
from .diagnostics import Diagnostics, Recorder

IMAGES = sorted(VideoSource.IMAGE_EXTENSIONS)
VIDEOS = ".mp4 .avi .mov .mkv .webm .m4v .mpg .mpeg".split()


def media_path(name, extensions):
    path = Path(name)
    if not path.is_file() or path.suffix.lower() not in extensions:
        raise ValueError(f"Choose an existing file ({', '.join(extensions)}).")
    return path


def read_words(path=None, text="", arabic=False):
    if path is not None:
        file = media_path(path, [".txt"])
        if file.stat().st_size > 1024 * 1024:
            raise ValueError("Choose a word list under 1 MB.")
        text = file.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    if arabic:
        return load_arabic_words(lines)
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
    arabic: bool = False
    free: bool = False
    extension: str | None = None
    max_frames: int | None = None


@dataclass
class View:
    image: QImage
    state: str
    grid: str
    fps: float
    statuses: tuple
    reason: str
    diagnostics: Diagnostics
    geometry: SimpleNamespace
    mirrored: bool

    def selected_image(self, index, mirror=False, path_index=0):
        if path_index == 0 and mirror == self.mirrored and (index < 0 or self.geometry.results is None):
            return self.image
        overlay = WordOverlay(selected=index if index >= 0 else None)
        overlay.path_index = path_index
        frame = overlay.draw(self.diagnostics.frame, self.geometry,
                             self.diagnostics.timings["Tracker"][0], mirror=mirror)
        return image_copy(frame)


def image_copy(frame):
    h, w = frame.shape[:2]
    return QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888).copy()


class Worker(QThread):
    """Own capture in this thread. Publish only the latest complete frame."""

    image_ready = Signal(object)

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.stop = Event()
        self.paused = Event()
        self.correct = Event()
        self.mirror = Event()
        self.latest = None
        self.error = ""
        self.frames_processed = 0

    def reached_frame_limit(self):
        limit = self.session.max_frames
        return limit is not None and self.frames_processed >= limit

    def run(self):
        try:
            with use_backend(self.session.backend):
                stream = VideoSource(self.session.source, extension=self.session.extension)
                try:
                    if stream.source_type == "image_folder":
                        for path in stream.image_paths:
                            if self.stop.is_set() or self.reached_frame_limit():
                                break
                            ok, frame = stream.read()
                            view = self.process(stream, frame, path) if ok else None
                            if not self.stop.is_set():
                                self.image_ready.emit(view)
                    else:
                        self.process(stream)
                finally:
                    stream.release()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__

    def process(self, stream, frame=None, image_path=None):
        tracker = (ArabicGridTracker if self.session.arabic else GridTracker)(self.session.words, free=self.session.free)
        overlay = WordOverlay()
        recorder = Recorder(SimpleNamespace(source=image_path, source_type="image") if image_path else stream)
        still = image_path is not None or stream.source_type == "image"
        video = stream.source_type == "video"
        rate = stream.cap.get(cv2.CAP_PROP_FPS) if video else 0
        interval = 1 / rate if 0 < rate <= 240 else 0
        corrected = False
        count = 0
        average = None
        while not self.stop.is_set():
            if self.paused.is_set():
                self.stop.wait(0.03)
                continue
            start = perf_counter()
            if not still or (count == 0 and frame is None):
                ok, frame = stream.read()
                if not ok or frame is None:
                    if video and count:
                        return
                    raise ValueError("Cannot read the source. Check the file or camera index.")
            if stream.source_type == "camera":
                requested = self.correct.is_set()
                if requested != corrected:
                    corrected = requested
                    tracker.reset()
                    overlay = WordOverlay()
                    recorder = Recorder(stream)
                recorder.media["Horizontal flip"] = "Yes" if corrected else "No"
                if corrected:
                    frame = cv2.flip(frame, 1)
            if self.stop.is_set():
                return
            read_ms = (perf_counter() - start) * 1000
            metrics = tracker.step(frame)
            rendering = perf_counter()
            mirrored = self.mirror.is_set()
            output = overlay.draw(frame, tracker, metrics["ms"], mirror=mirrored)
            render_ms = (perf_counter() - rendering) * 1000
            diagnostics = recorder.snapshot(frame, tracker, metrics, read_ms, render_ms)
            image = image_copy(output)
            # Immutable per-frame geometry allows selecting paths on paused or finished media.
            geometry = SimpleNamespace(
                quad=diagnostics.quad, corner_ids=tracker.corner_ids, rows=tracker.rows, cols=tracker.cols, cell=tracker.cell,
                rotation=tracker.rotation, measured=tracker.measured, bounds=tracker.bounds,
                state=tracker.state, board_id=tracker.board_id, results=tracker.results,
                occluded=tracker.occluded, free=tracker.free)
            elapsed = max(perf_counter() - start, interval, 0.0001)
            average = elapsed if average is None else average * .85 + elapsed * .15
            grid = f"{tracker.rows} × {tracker.cols}" if tracker.rows else "—"
            results = tracker.results or {}
            statuses = tuple(results.get(w, {}).get("status") for w in self.session.words)
            view = View(image, tracker.state.value, grid, 1 / average,
                               statuses, tracker.reason, diagnostics, geometry, mirrored)
            if image_path is None:
                self.latest = view
            count += 1
            self.frames_processed += 1
            if self.reached_frame_limit():
                return view
            if still and count >= 12:
                return view
            if interval:
                self.stop.wait(max(0, interval - (perf_counter() - start)))
