"""Frame diagnostics published by the capture thread, independent of Qt widgets."""
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Diagnostics:
    frame: np.ndarray
    quad: np.ndarray | None
    layout: tuple
    index: int
    reading: tuple
    results: dict
    media: dict
    tracking: dict
    timings: dict
    history: tuple


def number(value, suffix=""):
    return "—" if value is None else f"{value:.2f}{suffix}"


class Recorder:
    def __init__(self, stream):
        self.history = deque(maxlen=150)
        self.totals = Counter()
        self.counts = Counter()
        self.states = Counter()
        self.rate = self.length = 0
        self.media = {"Source": str(stream.source), "Type": stream.source_type.title()}
        if stream.source_type != "camera":
            self.media["File size"] = f"{Path(stream.source).stat().st_size / 1048576:.2f} MiB"
        if stream.source_type == "video":
            self.rate = stream.cap.get(cv2.CAP_PROP_FPS)
            self.length = int(stream.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if self.rate > 0:
                self.media["Source FPS"] = number(self.rate)
                if self.length > 0:
                    self.media["Duration"] = number(self.length / self.rate, " s")

    def snapshot(self, frame, t, metrics, read_ms, render_ms):
        index = t.frame_count
        media = self.media.copy()
        if getattr(t, "bilateral", False):
            media["Bilateral"] = True
        media["Resolution"] = f"{frame.shape[1]} × {frame.shape[0]} px"
        media["Format"] = f"BGR · {frame.dtype}"
        if media["Type"] == "Image":
            media["Stabilization pass"] = f"{index} / 12"
        else:
            media["Frame"] = f"{index} / {self.length}" if self.length > 0 else str(index)
            if self.rate > 0:
                media["Position (nominal)"] = number((index - 1) / self.rate, " s")
        self.states[t.state.value] += 1
        tracking = {
            "State": t.state.value, "Reason": t.reason or "—",
            "Visible area": f"{t.visible:.1%}" if t.quad is not None else "—",
            "Sharpness": number(t.blur), "Inliers": t.inliers,
            "Projection error": number(t.error, " px"),
            "Occluded cells": "—" if t.occluded is None else int(t.occluded.sum()),
            "Stable frames": t.stable, "Track age": t.track_age,
            "Detections": t.detections, "Reads": t.reads, "Searches": t.searches,
            "Votes": f"{len(t.votes)} / {t.votes.maxlen}",
            "Last read": t.last_read_frame or "—", "Accepted frame": t.accepted_frame or "—",
            "Rotation": "—" if t.rotation is None else f"{t.rotation * 90}°",
            "Cell width": f"{t.cell} px" if t.cell else "—",
            "Frames by state": " · ".join(f"{k} {v}" for k, v in self.states.items()),
        }
        if t.quad is not None and t.state.value != "LOST":
            for i, (x, y) in enumerate(t.quad[np.argsort(t.corner_ids)], 1):
                tracking[f"Corner {i} (x, y)"] = f"{x:.1f}, {y:.1f}"
        times = {"Read": read_ms, **{k.title(): v for k, v in metrics["timing_ms"].items()},
                 "Tracker": metrics["ms"], "Overlay": render_ms,
                 "Total": read_ms + metrics["ms"] + render_ms}
        self.totals.update(times)
        self.counts.update(times.keys())
        self.history.append((times["Total"], t.inliers, t.visible * 100, t.error, t.blur))
        timings = {k: (times.get(k), self.totals[k] / n, n) for k, n in self.counts.items()}
        # Accepted recognition arrays and results are replaced, never edited by GridTracker.
        reading = (t.matrix, t.confidence, t.margins, t.candidates)
        quad = t.quad.copy() if t.quad is not None and t.state.value != "LOST" else None
        layout = (t.rows, t.cols, t.cell, t.measured, t.rotation)
        return Diagnostics(frame, quad, layout, index, reading,
                           t.results or {}, media, tracking, timings, tuple(self.history))
