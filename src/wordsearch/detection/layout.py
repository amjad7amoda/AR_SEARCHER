from wordsearch import backend
import cv2
import numpy as np
from wordsearch.config import DIRECTIONS
from wordsearch.detection.perspective import warp_grid
from wordsearch.preprocessing.thresholding import letter_binary_mask


def count_cells_from_profile(profile, min_n=3, max_n=None):
    L = len(profile)
    if max_n is None:
        max_n = max(min_n, L // 6)
    scores = {}

    for n in range(min_n, max_n + 1):
        P = L / n
        half = max(1, int(0.1 * P))

        def window_mean(c):
            a = max(0, int(round(c - half)))
            b = min(L, int(round(c + half)) + 1)
            return profile[a:b].mean()

        centers = np.mean([window_mean((k + 0.5) * P) for k in range(n)])
        bounds = np.mean([window_mean(k * P) for k in range(1, n)])

        scores[n] = (centers - bounds) / (centers + bounds + 1e-6) * min(1, centers / (profile.mean() + 1e-6))

    best = max(scores, key=scores.get)
    return best, scores


def components(gray):
    """Remove long rules and retain components near the typical glyph height."""
    mask = letter_binary_mask(gray)
    h, w = mask.shape
    for kernel in [(w // 5, 1), (1, h // 5)]:
        lines = backend.opening(mask, np.ones(kernel[::-1], np.uint8))
        mask[backend.dilation(lines, np.ones((3, 3), np.uint8)) > 0] = 0
    _, stats = backend.component_stats(mask)
    x, y, a, b, area = stats[1:].T
    keep = (b > h * 0.014) & (b < h * 0.13) & (a < w * 0.13) & (area > h * w * 8.5e-05) & (x > 1) & (y > 1) & (x + a < w - 1) & (y + b < h - 1)
    if not keep.any():
        return np.empty((0, 2))
    typical = np.median(b[keep])
    keep &= (b >= 0.45 * typical) & (b < 1.6 * typical)
    return np.c_[x + a / 2, y + b / 2][keep]

def lattice(points):
    """Assign integer offsets along mutual links in the largest connected group."""
    if not 9 <= len(points) <= 1200:
        return None
    diff = points[None, :, :] - points[:, None, :]
    dist = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(dist, np.inf)
    pitch = np.median(dist.min(axis=1))
    links = [[] for _ in points]
    for axis in (0, 1):
        along, across = (diff[:, :, axis], diff[:, :, 1 - axis])
        cost = np.where((along > 0.43 * pitch) & (along < 1.65 * pitch) & (abs(across) < 0.48 * along), dist, np.inf)
        previous = cost.argmin(axis=0)
        step = np.array([axis, 1 - axis])
        for i, j in enumerate(cost.argmin(axis=1)):
            if np.isfinite(cost[i, j]) and previous[j] == i:
                links[i].append((j, step))
                links[j].append((i, -step))
    seen = set()
    best = {}
    for start in range(len(points)):
        if start in seen:
            continue
        coords = {start: np.zeros(2, int)}
        queue = [start]
        for i in queue:
            for j, step in links[i]:
                if j not in coords:
                    coords[j] = coords[i] + step
                    queue.append(j)
        seen.update(queue)
        if len(coords) > len(best):
            best = coords
    rc = np.array(list(best.values()))
    rc -= rc.min(axis=0)
    rows, cols = rc.max(axis=0) + 1
    return (rows, cols, rc, points[list(best)])

def rule_count(mask):
    # Every boundary must span much of the board and agree with a common pitch.
    peaks = np.flatnonzero(mask.mean(0) > .43 * 255)
    if not peaks.size:
        return None
    centers = np.array([g.mean() for g in np.split(peaks, np.where(np.diff(peaks)>3)[0]+1)])
    n = len(centers)-1
    if n >= 3:
        error = abs(centers - np.linspace(0, mask.shape[1]-1, n+1)).max() * n / mask.shape[1]
        if error < .15:
            return n, 1-error


def sampling_grid(layout):
    # Smooth the displacement of measured centers relative to the planar warp.
    image = layout["warped"]
    centers = layout["measured"]
    if centers is None:
        return image
    h, w = image.shape
    rows, cols = centers.shape[:2]
    y, x = np.indices((rows, cols), dtype=np.float32)
    offsets = centers - np.dstack((x+.5, y+.5)) * layout["cell"]
    displacement = cv2.resize(offsets, (w,h), interpolation=cv2.INTER_CUBIC)
    y, x = np.indices(image.shape, dtype=np.float32)
    return cv2.remap(image, x+displacement[:,:,0], y+displacement[:,:,1],
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def analyze_grid_layout(gray_full, quad, rough, cell=64, min_score=0.15):

    binary = letter_binary_mask(rough)
    col_profile = binary.sum(axis=0) / 255.0
    row_profile = binary.sum(axis=1) / 255.0

    n_cols, col_scores = count_cells_from_profile(col_profile)
    n_rows, row_scores = count_cells_from_profile(row_profile)

    confidence = min(col_scores[n_cols], row_scores[n_rows])

    # Normalize resolution for component measurements, independently of cell count.
    size = 600
    sample = warp_grid(gray_full, quad, size, size)[0]
    mask = letter_binary_mask(sample)
    vertical, horizontal = rule_count(mask), rule_count(mask.T)
    points = components(sample)
    graph = lattice(points)
    measured = None
    method = "profiles"
    if vertical and horizontal:
        n_cols, sx = vertical
        n_rows, sy = horizontal
        method = "rules"
        occupied = np.unique((points * [n_cols,n_rows] / size).astype(int), axis=0)
        confidence = min(sx, sy, len(occupied)/(n_rows*n_cols))
        if confidence < .65:
            confidence = 0.
    elif graph is not None:
        rows, cols, rc, xy = graph
        # Trim a single sparse edge only when the projection confirms one fewer cell.
        for axis, count, scores in ((0, n_rows, row_scores), (1, n_cols, col_scores)):
            if (rows, cols)[axis] != count + 1 or scores[count] < .85:
                continue
            hits = np.bincount(rc[:, axis], minlength=count + 1)
            sparse = hits[[0, -1]] <= max(1, .15 * (cols, rows)[axis])
            if sparse.sum() != 1:
                continue
            keep = rc[:, axis] != (0 if sparse[0] else count)
            rc, xy = rc[keep], xy[keep]
            rc -= rc.min(axis=0)
            rows, cols = rc.max(axis=0) + 1
        coverage = len(np.unique(rc, axis=0)) / (rows*cols)
        support = len(rc) / len(points)
        if min(rows,cols) >= 3 and coverage >= .88 and support >= .75:
            n_rows, n_cols = int(rows), int(cols)
            method = "mutual neighbors"
            confidence = min(coverage, support)
            if len(rc) == rows*cols and coverage == 1:
                centers = np.empty((n_rows,n_cols,2),np.float32)
                centers[rc[:,0],rc[:,1]] = xy * [cols*cell/size,rows*cell/size]
                if (np.diff(centers[:,:,0],axis=1).min() > .35*cell and
                        np.diff(centers[:,:,1],axis=0).min() > .35*cell):
                    measured = centers
    # Incomplete components are common in blurred frames. Require strong
    # projection contrast and two-dimensional spatial coverage in this case.
    if method == "profiles":
        occupied = np.unique((points * [n_cols,n_rows] / size).astype(int), axis=0)
        if confidence < .45 or len(occupied) < .6*n_cols*n_rows:
            confidence = 0.

    layout = {
        "method": method, "measured": measured,
        "accepted": confidence >= min_score,
        "confidence": confidence,
        "n_rows": n_rows, "n_cols": n_cols,
        "col_profile": col_profile, "row_profile": row_profile,
        "col_scores": col_scores, "row_scores": row_scores,
        "rough": rough, "cell": cell,
    }

    top, bottom = np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[3] - quad[2])
    left, right = np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2])
    layout["cell_w_src"] = (top + bottom) / 2 / n_cols
    layout["cell_h_src"] = (left + right) / 2 / n_rows

    if not layout["accepted"]:
        return layout

    final_w, final_h = n_cols * cell, n_rows * cell
    warped, H, H_inv = warp_grid(gray_full, quad, final_w, final_h, cal_H_inv=True)
    layout["warped"] = warped
    layout["ocr_warped"] = sampling_grid(layout)
    layout["H"], layout["H_inv"] = H, H_inv

    return layout


def cell_neighbors(R, C):
    # The (up to) 8 neighbours of every cell.
    neighbors = {}
    for r in range(R):
        for c in range(C):
            neighbors[(r, c)] = [
                (r + dr, c + dc) for dr, dc in DIRECTIONS.values()
                if 0 <= r + dr < R and 0 <= c + dc < C
            ]
    return neighbors


def build_cell_map(layout):
    R, C, cell = layout["n_rows"], layout["n_cols"], layout["cell"]

    xs = (np.arange(C) + 0.5) * cell
    ys = (np.arange(R) + 0.5) * cell
    gx, gy = np.meshgrid(xs, ys)
    centers_warp = np.stack([gx, gy], axis=-1).astype(np.float32)

    if layout.get("measured") is not None:
        centers_warp = layout["measured"]
    centers_img = backend.project_points(
        centers_warp.reshape(-1, 1, 2), layout["H_inv"]
    ).reshape(R, C, 2)

    neighbors = cell_neighbors(R, C)

    return {"n_rows": R, "n_cols": C, "cell": cell,
            "centers_warp": centers_warp, "centers_img": centers_img,
            "neighbors": neighbors}


def get_cell_image(warped, r, c, cell):

    return warped[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
