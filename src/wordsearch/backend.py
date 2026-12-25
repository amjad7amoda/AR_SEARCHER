"""Context-local selection and adapters for the operations implemented in NumPy."""
from contextlib import contextmanager
from contextvars import ContextVar

import cv2
import numpy as np

from . import core

_backend = ContextVar("wordsearch_backend", default="opencv")


def current_backend():
    return _backend.get()


@contextmanager
def use_backend(name):
    """Select operations for this scope only, restoring the caller's choice on exit."""
    if name not in ("opencv", "manual"):
        raise ValueError(f"Unknown backend {name!r}")
    token = _backend.set(name)
    try:
        yield
    finally:
        _backend.reset(token)


def perspective(src, dst):
    if current_backend() == "manual":
        return core.compute_homography(src, dst)
    return cv2.getPerspectiveTransform(src, dst)


def warp(image, matrix, size):
    if current_backend() == "manual":
        return core.inverse_warp_bilinear(image, matrix, *size, pipeline_mode=True)
    return cv2.warpPerspective(image, matrix, size)


def project_points(points, matrix):
    if current_backend() == "manual":
        xy = core.transform_points(points.reshape(-1, 2), matrix)
        return xy.reshape(points.shape).astype(points.dtype)
    return cv2.perspectiveTransform(points, matrix)


def estimate_motion(before, after, threshold):
    if current_backend() == "manual":
        try:
            return core.compute_homography_ransac(
                before.reshape(-1, 2), after.reshape(-1, 2), threshold=threshold, seed=0
            )
        except (ValueError, np.linalg.LinAlgError):
            return None, None
    return cv2.findHomography(before, after, cv2.RANSAC, threshold)


def opening(image, kernel):
    if current_backend() == "manual":
        return core.opening(image, kernel)
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)


def closing(image, kernel):
    if current_backend() == "manual":
        return core.closing(image, kernel)
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)


def dilation(image, kernel):
    if current_backend() == "manual":
        return core.dilation(image, kernel)
    return cv2.dilate(image, kernel)


def component_stats(mask):
    """Return labels and [left, top, width, height, area] including background."""
    if current_backend() == "opencv":
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        return labels, stats
    count, labels = core.connected_components(mask)
    y, x = np.indices(labels.shape, dtype=np.int32)
    stats = np.zeros((count, 5), np.int32)
    stats[:, 4] = np.bincount(labels.ravel(), minlength=count)
    for axis, coords in enumerate((x, y)):
        lo, hi = stats[:, axis], stats[:, axis + 2]
        lo.fill(coords.max() + 1)
        np.minimum.at(lo, labels, coords)
        np.maximum.at(hi, labels, coords)
        hi += 1 - lo
    if not stats[0, 4]:
        stats[0] = [-1, np.iinfo(np.int32).max, 0, 0, 0]
    return labels, stats


def template_scores(letters, bank):
    """The solver's letters and templates are L2-normalized before comparison."""
    if current_backend() == "manual":
        # Each bank column is one flattened glyph. The sliding window visits
        # exactly one complete template at a time, never adjacent fragments.
        columns = bank.T.astype(np.float64)
        return np.vstack([core.ncc(columns, letter[:, None]) for letter in letters]).astype(np.float32)
    return cv2.gemm(letters, bank, 1, None, 0, flags=cv2.GEMM_2_T)
