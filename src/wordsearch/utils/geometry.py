import numpy as np


def grid_size_from_quad(quad, max_side=1000):
    top    = np.linalg.norm(quad[0] - quad[1])
    bottom = np.linalg.norm(quad[3] - quad[2])
    left   = np.linalg.norm(quad[0] - quad[3])
    right  = np.linalg.norm(quad[1] - quad[2])

    w, h = max(top, bottom), max(left, right)
    s = min(1.0, max_side / max(w, h))
    return int(round(w * s)), int(round(h * s))


def planar_centers(measured, bounds, rows, cols, cell):
    """Return physical cell centers before projection, never OCR pixel coordinates."""
    if measured is not None:
        return measured
    left, top, right, bottom = bounds or (0, 0, cols * cell, rows * cell)
    y, x = np.indices((rows, cols), dtype=np.float32)
    return np.dstack((left + (x + .5) * (right-left)/cols,
                      top + (y + .5) * (bottom-top)/rows))
