"""Reproducible, display-free tests with known motion and printed ground truth."""
import json

import cv2
import numpy as np

from compare_notebook import EXAMPLE, ROWS
from wordsearch import GridTracker, WordOverlay
from wordsearch.evaluation.metrics import (
    calculate_psnr, corner_rmse, measure_read, test_frame, tilt_homography,
)
from wordsearch.preprocessing.filters import FILTERS, motion_blur
from wordsearch.preprocessing.thresholding import threshold_cell
from wordsearch.utils.timing import measure_execution_time

SAMPLE = "data/en_grids/example_1.png"
TRUTH = np.array([list(r) for r in ROWS["example"].split()])


def robustness(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    noisy = np.clip(gray + np.random.default_rng(42).normal(0, 15, gray.shape), 0, 255).astype("uint8")
    shaded = (gray * np.linspace(.25, 1, gray.shape[1])).astype("uint8")

    def accuracy(img):
        return measure_read(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), TRUTH, EXAMPLE)[1]

    filters = {}
    for name, fn in FILTERS.items():
        filtered, ms = measure_execution_time(fn, noisy)
        filters[name] = dict(ms=ms, psnr=calculate_psnr(gray, filtered), accuracy=accuracy(filtered))
    thresholds = {method: accuracy(255 - threshold_cell(shaded, method)) for method in ("otsu", "adaptive")}
    tilt = {}
    for angle in range(0, 71, 10):
        transform = tilt_homography(angle, (640, 360), 1100)
        warped = cv2.warpPerspective(frame, transform, (1280, 720), borderValue=(235,)*3)
        tilt[angle] = measure_read(warped, TRUTH, EXAMPLE)
    scale = {}
    for factor in (1, .85, .7, .55, .4, .3, .2):
        small = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        scale[factor] = measure_read(small, TRUTH, EXAMPLE)
    return dict(filters=filters, noisy=accuracy(noisy), thresholds=thresholds,
                motion_blur=accuracy(motion_blur(gray)), tilt=tilt, scale=scale)


def tracking(frame):
    tracker = GridTracker(EXAMPLE)
    overlay = WordOverlay()
    times = []
    for _ in range(50):
        metrics = tracker.step(frame)
        _, ms = measure_execution_time(overlay.draw, frame, tracker, metrics["ms"])
        times.append(metrics["ms"] + ms)
    detections = tracker.detections
    initial = tracker.quad.copy()
    errors = []
    for x in range(1, 21):
        moved = cv2.warpAffine(frame, np.float32([[1, 0, x], [0, 1, 0]]), (1280, 720))
        metrics = tracker.step(moved)
        overlay.draw(moved, tracker, metrics["ms"])
        errors.append(corner_rmse(overlay.quad, initial + [x, 0]))
    # Cover the upper-left quarter after lock, in physical grid coordinates.
    q = tracker.quad
    region = np.array([q[0], (q[0]+q[1])/2, q.mean(axis=0), (q[0]+q[3])/2])
    hidden = moved.copy()
    cv2.fillConvexPoly(hidden, np.int32(region), (65, 110, 150))
    states = [tracker.step(hidden)["state"] for _ in range(10)]
    view = overlay.draw(hidden, tracker, 10)
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.int32(region), 1)
    interior = cv2.erode(mask, np.ones((9, 9), np.uint8)).astype(bool)
    return dict(median_fps=float(np.median(1000/np.array(times))),
                detections_at_50=detections,
                translated_corner_rmse_px=float(np.sqrt(np.mean(np.square(errors)))),
                covered_track_frames=states.count("TRACK"), covered_cells_flagged=int(tracker.occluded[:5,:5].sum()),
                overlay_pixels_inside_cover=int(np.any(view[interior] != hidden[interior], axis=1).sum()))


if __name__ == "__main__":
    cv2.setNumThreads(3)
    sample = test_frame(SAMPLE)
    print(json.dumps(dict(tracking=tracking(sample), robustness=robustness(sample)), indent=2))
