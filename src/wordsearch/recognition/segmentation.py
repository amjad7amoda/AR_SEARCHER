from wordsearch import backend
import cv2
import numpy as np
from wordsearch.config import NORMALIZED_SIZE
from wordsearch.detection.layout import get_cell_image
from wordsearch.preprocessing.thresholding import letter_binary_mask


def get_cells(warped, n_rows, n_cols, cell_size):
    cells = []
    for r in range(n_rows):
        for c in range(n_cols):
            cells.append(get_cell_image(warped, r, c, cell_size))
    return np.array(cells)


def soft_ink(cell_img):
    return cv2.subtract(int(np.median(cell_img)), cell_img)


def extract_letter_component(binary):
    labels, stats = backend.component_stats(binary)
    if len(stats) < 2:
        return np.zeros_like(binary)
    label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == label).astype(np.uint8) * 255


def normalize_letter(letter_mask, ink, size=NORMALIZED_SIZE):
    points = cv2.findNonZero(letter_mask)
    if points is None:
        return np.zeros((size, size), np.float32), 1.0

    x, y, w, h = cv2.boundingRect(points)
    crop = ink[y:y+h, x:x+w]
    normalized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
    normalized = normalized.astype(np.float32)
    normalized /= max(1, cv2.norm(normalized))
    return normalized, w / h


def preprocess_letter(cell_img):
    ink = soft_ink(cell_img)
    if ink.max() < 12:
        return np.zeros((NORMALIZED_SIZE, NORMALIZED_SIZE), np.float32), 1.0

    _, binary = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    letter_mask = extract_letter_component(binary)
    return normalize_letter(letter_mask, ink)


def profile_bounds(profile, count):

    length = len(profile)
    pitch = length / count
    active = profile > 0.18 * np.percentile(profile, 95)
    edges = np.diff(np.r_[0, active, 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)

    bands = []
    for left, right in zip(starts, ends):
        if right - left < 0.06 * pitch:
            continue
        if bands and left - bands[-1][1] < 0.16 * pitch:
            bands[-1][1] = right
        else:
            bands.append([left, right])
    centers = np.array([(l + r) / 2 for l, r in bands if r - l >= 0.15 * pitch])
    if len(centers) != count:
        return 0, length
    step, first = np.polyfit(np.arange(count), centers, 1)
    if step < 0.75 * pitch or np.max(abs(np.diff(centers) - step)) > 0.2 * step:
        return 0, length
    return max(0, round(first - step / 2)), min(length, round(first + (count - 0.5) * step))


def letter_grid_bounds(warped, n_rows, n_cols):
    mask = letter_binary_mask(warped)
    y, x = round(0.18 * mask.shape[0] / n_rows), round(0.18 * mask.shape[1] / n_cols)
    mask[:y] = mask[-y:] = 0
    mask[:, :x] = mask[:, -x:] = 0
    top, bottom = profile_bounds(mask.sum(axis=1), n_rows)
    left, right = profile_bounds(mask.sum(axis=0), n_cols)
    return left, top, right, bottom


def align_letter_grid(warped, n_rows, n_cols):
    left, top, right, bottom = letter_grid_bounds(warped, n_rows, n_cols)
    return warped[top:bottom, left:right]


def prepare_cells(warped, n_rows, n_cols, cell_size):

    aligned = align_letter_grid(warped, n_rows, n_cols)
    board = cv2.resize(aligned, (n_cols * 48, n_rows * 48), interpolation=cv2.INTER_AREA)
    cells = get_cells(board, n_rows, n_cols, 48)
    normalized, ratios = zip(*(preprocess_letter(cell[5:-5, 5:-5]) for cell in cells))
    return np.array(normalized).reshape(n_rows, n_cols, 24, 24), np.array(ratios).reshape(n_rows, n_cols)
