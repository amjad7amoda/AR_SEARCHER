"""B1 grid detection. Keep the English detector unchanged."""
import cv2
import numpy as np

from wordsearch import backend
from wordsearch.detection.layout import build_cell_map
from wordsearch.detection.perspective import warp_grid
from wordsearch.detection.pipeline import detect_grid


def faint_arabic_grid(image, cell=64):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    length = max(15, min(gray.shape)//14)
    def boundaries(plane):
        lines = backend.opening(255-plane, np.ones((length, 1), np.uint8))
        profile = (lines > 12).sum(axis=0)
        active = profile > max(.25*min(gray.shape), .7*profile.max())
        edges = np.diff(np.r_[0, active, 0])
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        centers = (starts + ends - 1) / 2
        if len(centers) < 4:
            return None
        pitch = np.median(np.diff(centers))
        if pitch < 10 or max(ends-starts) > .25*pitch or max(abs(np.diff(centers)-pitch)) > .15*pitch:
            return None
        return centers
    xs, ys = boundaries(gray), boundaries(gray.T)
    if xs is None or ys is None:
        return None
    cols, rows = len(xs)-1, len(ys)-1
    x, y = xs[[0,-1]], ys[[0,-1]]
    quad = np.array([[x[0],y[0]], [x[1],y[0]], [x[1],y[1]], [x[0],y[1]]], np.float32)
    warped, H, H_inv = warp_grid(gray, quad, cols*cell, rows*cell, cal_H_inv=True)
    width, height = (x[1] - x[0]) / cols, (y[1] - y[0]) / rows
    layout = dict(n_rows=rows, n_cols=cols, cell=cell, H=H, H_inv=H_inv,
                  warped=warped, ocr_warped=warped, accepted=True,
                  cell_w_src=width, cell_h_src=height)
    return dict(quad=quad, warped=warped, ocr_warped=warped, H=H, H_inv=H_inv,
                cell_map=build_cell_map(layout), layout=layout, cell_w_src=width, cell_h_src=height)


def detect_arabic_grid(image):
    """Return a grid and diagnostics for a BGR frame."""
    # Very small printed strokes lose contrast under bilateral smoothing.
    filtered = cv2.bilateralFilter(image, 5, 25, 25)
    detected, info = detect_grid(filtered)
    info["bilateral"] = True
    if detected is None:
        detected = faint_arabic_grid(image)
        if detected is not None:
            info.update(reason=None, method="faint_lines")
    elif min(detected["cell_w_src"], detected["cell_h_src"]) < 48:
        raw, raw_info = detect_grid(image)
        if raw is not None and raw["warped"].shape == detected["warped"].shape:
            detected, info = raw, raw_info
    return detected, info
