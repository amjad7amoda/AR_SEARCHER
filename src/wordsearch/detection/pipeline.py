from wordsearch import backend
import cv2
import numpy as np
from wordsearch.detection.contours import find_quad_candidates
from wordsearch.detection.contours import select_grid_quad
from wordsearch.detection.corners import order_corners_stable
from wordsearch.detection.corners import refine_corners
from wordsearch.detection.layout import analyze_grid_layout
from wordsearch.detection.layout import build_cell_map
from wordsearch.preprocessing.pipeline import downscale_frame
from wordsearch.preprocessing.thresholding import grid_binary_mask
from wordsearch.utils.timing import measure_execution_time


def detect_grid_quad(frame, scale=0.5, prev_quad=None):
    small = downscale_frame(frame, scale)
    gray_small, binary = grid_binary_mask(small)
    candidates = find_quad_candidates(binary)
    quad_small, score, rough, _ = select_grid_quad(gray_small, candidates)


    if quad_small is None:
        # Bridge small breaks in blurred borders. All geometry checks still apply.
        closed = backend.closing(binary, np.ones((3,3), np.uint8))
        quad_small, score, rough, _ = select_grid_quad(gray_small, find_quad_candidates(closed))

    if quad_small is None:
        return None, score, None

    sx = frame.shape[1] / small.shape[1]
    sy = frame.shape[0] / small.shape[0]
    quad_full = quad_small * np.array([sx, sy], dtype=np.float32)

    gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    quad_full = refine_corners(quad_full, gray_full)
    quad_full = order_corners_stable(quad_full, prev_quad)

    return quad_full, score, rough


def detect_grid(frame, scale=0.5, prev_quad=None):
    info = {"reason": None, "timing_ms": {}}

    (quad, quad_score, rough), t = measure_execution_time(detect_grid_quad, frame, scale, prev_quad)
    info["timing_ms"]["quad"] = t
    info["quad_score"] = quad_score

    if quad is None:
        info["reason"] = "no_quad"
        return None, info

    gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    layout, t = measure_execution_time(analyze_grid_layout, gray_full, quad, rough)
    info["timing_ms"]["layout"] = t
    info["layout_confidence"] = layout["confidence"]

    if not layout["accepted"]:
        info["reason"] = "bad_layout"
        return None, info

    cell_map, t = measure_execution_time(build_cell_map, layout)
    info["timing_ms"]["cell_map"] = t
    info["timing_ms"]["total"] = sum(info["timing_ms"].values())

    grid = {
        "quad": quad, "ocr_warped": layout["ocr_warped"],
        "H": layout["H"], "H_inv": layout["H_inv"],
        "warped": layout["warped"],
        "layout": layout,
        "cell_map": cell_map,
        "cell_w_src": layout["cell_w_src"], "cell_h_src": layout["cell_h_src"],
    }
    return grid, info
