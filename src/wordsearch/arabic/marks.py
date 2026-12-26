"""Isolate the main stroke and classify signed dot groups at the OCR scale."""
import cv2
import numpy as np

from wordsearch import backend
from wordsearch.recognition.segmentation import soft_ink


# Normalize a mark without stretching a dash into a square.
def mark_vector(mask):
    x, y, w, h = cv2.boundingRect(mask)
    scale = 20 / max(w, h)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    tile = np.zeros((24, 24), np.float32)
    i, j = (24-b)//2, (24-a)//2
    tile[i:i+b, j:j+a] = cv2.resize(mask[y:y+h, x:x+w], (a, b))
    tile -= tile.mean()
    return tile.ravel() / max(cv2.norm(tile), 1e-6)


# Simple geometric prototypes, independent of the test photos.
def mark_templates():
    vectors, values = [], []
    for count, centers in [(1, [(16,16)]), (2, [(10,16),(22,16)]),
                           (3, [(10,21),(22,21),(16,11)])]:
        for radius in (4, 6, 8):
            tile = np.zeros((32,32), np.uint8)
            for point in centers:
                cv2.circle(tile, point, radius, 255, -1)
            vectors.append(mark_vector(tile))
            values.append(count)
    for points in [[(4,16),(28,16)], [(4,9),(16,22),(28,9)], [(4,22),(16,9),(28,22)]]:
        tile = np.zeros((32,32), np.uint8)
        cv2.polylines(tile, [np.array(points)], False, 255, 6)
        vectors.append(mark_vector(tile))
        values.append(len(points))
    return np.array(vectors), np.array(values)

mark_bank, mark_values = mark_templates()


def count_mark(mark, components):
    _, _, w, h = cv2.boundingRect(mark)
    similarity = mark_bank @ mark_vector(mark)
    scores = np.array([similarity[mark_values == n].max() for n in (1,2,3)])
    # A horizontal pair can have a single connected core.
    moments = cv2.moments(mark)
    if w >= 1.75*h or (w > h and .05*len(mark) < h < .13*len(mark) and moments["mu20"] > 2.75*moments["mu02"]):
        scores[1] += .35
    elif components >= 3 or (components == 2 and w >= 1.05*h):
        scores[2] += .35
    elif min(w, h) >= .13*min(mark.shape) and cv2.countNonZero(mark) < .8*w*h:
        scores[2] += .18
    else:
        scores[0] += .18
    return int(scores.argmax()) + 1


def split_arabic_letter(cell):
    border = max(1, round(min(cell.shape) / 16))
    ink = soft_ink(cell[border:-border, border:-border])
    
    for plane in (ink, ink.T):
        plane[(plane > 20).mean(axis=1) > .85] = 0
    body, dots = np.zeros_like(ink), np.zeros_like(ink)
    if ink.max() < 12:
        return body, dots, 0
    
    # Sharpen only for segmentation. Keep the original grayscale for NCC.
    sharp = cv2.addWeighted(ink, 1.8, cv2.GaussianBlur(ink, (0,0), 2), -.8, 0)
    _, mask = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


    if backend.current_backend() == "manual":
        labels, stats = backend.component_stats(mask)
        count = len(stats)
        centers = np.array([np.argwhere(labels == i).mean(axis=0)[::-1]
                            if stats[i, 4] else (0, 0) for i in range(count)])
    else:
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return body, dots, 0
    main = 1 + stats[1:, 4].argmax()
    x, y, w, h, area = stats[main]
    if area < .005 * ink.size:
        return body, dots, 0
    body[labels == main] = ink[labels == main]
    span = max(w, h)
    sides = {1: [], -1: []}
    for i in range(1, count):
        left, top, width, height, pixels = stats[i]
        cx, cy = centers[i]
        if i == main or not max(2, .006*area) <= pixels <= .55*area:
            continue
        if width > .8*span or height > .5*span or not x-.2*span <= cx <= x+w+.2*span:
            continue
        if not y-.75*span <= cy <= y+h+.55*span:
            continue
        # The small stroke inside kaf is taller than a dot.
        if y < cy < y+h and height >= width and height > .19*span:
            if height >= 1.4*width or not body[y:y+h//4, x:x+w//2].any():
                continue
        dots[labels == i] = ink[labels == i]
        sides[1 if cy < centers[main,1] else -1].append(i)
    if all(sides.values()):
        return body, dots, None
    if not dots.any():
        return body, dots, 0
    sign = 1 if sides[1] else -1
    return body, dots, sign * count_mark(dots, len(sides[sign]))
