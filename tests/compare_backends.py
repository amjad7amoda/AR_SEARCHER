"""Run from the repository root with OPENBLAS_NUM_THREADS=1. Prints JSON."""
import json
from time import perf_counter

import cv2
import numpy as np

from compare_notebook import cases, LISTS, ROWS
from wordsearch import GridTracker, WordOverlay, solve_frame, use_backend
from wordsearch.evaluation.metrics import corner_rmse
from wordsearch.recognition.templates import get_templates

MODES = ("opencv", "manual")


def reading(matrix, words, design):
    if matrix is None:
        return None
    truth = ROWS.get(design, "").split()
    rows = ["".join(row) for row in matrix]
    return dict(shape=matrix.shape, rows=rows,
                correct=sum(a == b for a, b in zip("".join(rows), "".join(truth)))
                if truth and list(map(len, rows)) == list(map(len, truth)) else None,
                words={word: item["status"] for word, item in words.items()})


def compare_image(path, design):
    frame = cv2.imread(str(path))
    if path.name.startswith("iriun_raw"):
        frame = cv2.flip(frame, 1)
    record = {}
    grids = []
    for mode in MODES:
        with use_backend(mode):
            start = perf_counter()
            result = solve_frame(frame, LISTS[design])
            elapsed = 1000 * (perf_counter() - start)
        grids.append(result["grid"])
        answer = result["solution"]
        record[mode] = dict(ms=elapsed, result=None if answer is None else
                            reading(answer["matrix"], answer["words"], design))
        if mode == "opencv":
            reference = answer
    record["same_reading"] = record["opencv"]["result"] == record["manual"]["result"]
    if all(g is not None for g in grids):
        record["same_paths"] = reference["words"] == answer["words"]
        record["corner_delta_px"] = corner_rmse(grids[0]["quad"], grids[1]["quad"])
        x, y = [g["ocr_warped"] for g in grids]
        if x.shape == y.shape:
            record["ocr_input_mae"] = float(np.abs(x.astype(float) - y).mean())
    return record


def compare_video(path, design, limit=60):
    # Decode once. Each run receives the same unmodified BGR frames.
    cap = cv2.VideoCapture(path)
    try:
        frames = []
        for _ in range(limit):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Short video: {path}")
            frames.append(frame)
    finally:
        cap.release()
    result = {}
    corners, differences, state_logs = [], [], []
    reference = {}
    for mode in MODES:
        tracker = GridTracker(LISTS[design])
        overlay = WordOverlay()
        times, states = [], []
        with use_backend(mode):
            for i, frame in enumerate(frames):
                start = perf_counter()
                log = tracker.step(frame)
                view = overlay.draw(frame, tracker, log["ms"])
                times.append(perf_counter() - start)
                states.append(log["state"])
                if log["state"] != "TRACK":
                    continue
                # Exclude the status bar with its variable FPS counter.
                if mode == "opencv":
                    reference[i] = overlay.quad.copy(), view[:-120]
                elif i in reference:
                    quad, pixels = reference[i]
                    corners.append(corner_rmse(overlay.quad, quad))
                    differences.append(float(cv2.absdiff(pixels, view[:-120]).mean()))
        state_logs.append(states)
        result[mode] = dict(frames=len(states), tracked=states.count("TRACK"),
                            first_track=states.index("TRACK")+1 if "TRACK" in states else None,
                            detections=tracker.detections, reads=tracker.reads,
                            median_fps=float(np.median(1 / np.array(times))),
                            overall_fps=len(times) / sum(times),
                            final=reading(tracker.matrix, tracker.results, design))
    result["same_states"] = state_logs[0] == state_logs[1]
    result["common_track_frames"] = len(corners)
    if corners:
        result["corner_delta_rmse_px"] = float(np.sqrt(np.mean(np.square(corners))))
        result["ar_view_mae"] = float(np.mean(differences))
    return result


if __name__ == "__main__":
    cv2.setNumThreads(3)
    warmup = {}
    for mode in MODES:
        with use_backend(mode):
            start = perf_counter()
            get_templates()
            warmup[mode] = 1000 * (perf_counter() - start)
    images = {str(p): compare_image(p, design) for p, design in cases()}
    videos = {name: compare_video(f"data/videos/{name}.mp4", design)
              for name, design in [("test_video", "example"), ("test_video_2", "reading")]}
    print(json.dumps(dict(template_ms=warmup, images=images, videos=videos), indent=2))
