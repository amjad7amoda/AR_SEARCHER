import cv2
import numpy as np
from wordsearch.detection.corners import order_corners
from wordsearch.detection.perspective import warp_grid
from wordsearch.utils.geometry import grid_size_from_quad


def find_quad_candidates(binary, min_area_ratio=0.02, max_area_ratio=0.9, min_children=9):
    h, w = binary.shape[:2]
    frame_area = h * w
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if hierarchy is None:
        return []

    hierarchy = hierarchy[0]
    children = np.zeros(len(contours), dtype=int)
    for row in hierarchy:
        parent = row[3]
        if parent != -1:
            children[parent] += 1

    candidates = []
    for i, contour in enumerate(contours):
        if children[i] < min_children:
            continue

        area = cv2.contourArea(contour)
        if area < min_area_ratio * frame_area or area > max_area_ratio * frame_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            hull = cv2.convexHull(contour)
            approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            candidates.append((area, approx.reshape(4, 2).astype(np.float32)))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [quad for _, quad in candidates]


def periodicity(profile, min_lag, max_lag):
    p = np.convolve(profile, np.ones(5) / 5, mode="same")
    p = p - p.mean()

    if p.std() < 1e-6:
        return 0.0

    ac = np.correlate(p, p, mode="full")[len(p) - 1:]
    ac = ac / ac[0]
    seg = ac[min_lag - 1:max_lag + 1]
    is_peak = (seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:])
    values = seg[1:-1][is_peak]

    return float(values.max()) if values.size else 0.0


def grid_score(gray, quad):
    q = order_corners(quad)
    out_w, out_h = grid_size_from_quad(quad, max_side=400)
    warped, _, _ = warp_grid(gray, q, out_w, out_h)
    H, W = warped.shape
    binary = cv2.adaptiveThreshold(warped, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)

    col_profile = binary.sum(axis=0) / 255.0
    row_profile = binary.sum(axis=1) / 255.0
    per_x = periodicity(col_profile, 5, W // 3)
    per_y = periodicity(row_profile, 5, H // 3)

    score = max(0.0, min(per_x, per_y))
    return score, {"per_x": round(per_x, 2), "per_y": round(per_y, 2)}, q, warped


def select_grid_quad(gray, candidates, min_score=0.15):
    results = []
    for quad in candidates:
        score, info, q, warped = grid_score(gray, quad)
        results.append((score, q, info, warped))

    if not results:
        return None, 0.0, None, results

    best_score, best_quad, _ , best_warp = max(results, key=lambda r: r[0])

    if best_score < min_score:
        return None, best_score, None, results

    return best_quad, best_score, best_warp, results
