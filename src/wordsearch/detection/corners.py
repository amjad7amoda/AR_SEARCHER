import cv2
import numpy as np


def order_corners(quad):
    center = quad.mean(axis=0)
    angles = np.arctan2(
        quad[:, 1] - center[1],
        quad[:, 0] - center[0]
    )
    return quad[np.argsort(angles)].astype(np.float32)


def refine_corners(q, gray, win=5):
    h, w = gray.shape[:2]
    refined = q.copy()
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)

    for i, (x, y) in enumerate(q):
        if win + 2 < x < w - win - 2 and win + 2 < y < h - win - 2:
            pt = np.array([[[x, y]]], dtype=np.float32)
            new_pt = cv2.cornerSubPix(gray, pt, (win, win), (-1, -1), criteria)
            if np.linalg.norm(new_pt[0, 0] - q[i]) <= win:
                refined[i] = new_pt[0, 0]

    return refined


def order_corners_stable(quad, prev_quad=None):
    q = quad.copy()
    if prev_quad is None:
        start = int(np.argmin(q.sum(axis=1)))
        return np.roll(q, -start, axis=0)

    def cost(shift):
        return np.linalg.norm(
            np.roll(q, -shift, axis=0) - prev_quad,
            axis=1
        ).sum()

    return np.roll(q, -min(range(4), key=cost), axis=0)
