"""Compare the two implementations on identical inputs from one actual board."""
import json
from time import perf_counter

import cv2
import numpy as np

from wordsearch import backend, core, use_backend
from wordsearch.detection.pipeline import detect_grid
from wordsearch.preprocessing.thresholding import letter_binary_mask
from wordsearch.recognition.segmentation import prepare_cells
from wordsearch.recognition.templates import get_templates


def compare(function, repetitions=3):
    values = {}
    timings = {}
    for mode in ("opencv", "manual"):
        with use_backend(mode):
            durations = []
            for _ in range(repetitions):
                start = perf_counter()
                values[mode] = function()
                durations.append(1000 * (perf_counter() - start))
            timings[mode] = float(np.median(durations))
    diff = np.abs(values["opencv"].astype(float) - values["manual"])
    return dict(ms=timings, max_abs=float(diff.max()), mae=float(diff.mean()))


def main():
    cv2.setNumThreads(3)
    frame = cv2.imread("data/en_grids/example_1.png")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grid, _ = detect_grid(frame)
    patch = grid["warped"]
    height, width = patch.shape
    dst = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    quad = grid["quad"]
    mask = letter_binary_mask(patch)
    kernel = np.ones((3, 3), np.uint8)
    letters, _ = prepare_cells(grid["ocr_warped"], 10, 10, 64)
    bank, _ = get_templates()
    points = grid["cell_map"]["centers_img"].reshape(-1, 1, 2)
    moved = points + np.float32([5, 2])
    moved[::8] += 40

    def motion():
        matrix, _ = backend.estimate_motion(points, moved, 2)
        return core.transform_points(quad, matrix)

    results = {
        "dlt": compare(lambda: backend.perspective(quad, dst)),
        "projection_px": compare(lambda: backend.project_points(points, grid["H"])),
        "ransac_projected_corners_px": compare(motion),
        "warp": compare(lambda: backend.warp(gray, grid["H"], (width, height))),
        "opening": compare(lambda: backend.opening(mask, kernel)),
        "closing": compare(lambda: backend.closing(mask, kernel)),
        "dilation": compare(lambda: backend.dilation(mask, kernel)),
        "components": compare(lambda: core.ordered_labels(backend.component_stats(mask)[0])),
        "ncc": compare(lambda: backend.template_scores(letters.reshape(100, -1), bank)),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
