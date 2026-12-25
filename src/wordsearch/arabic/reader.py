"""Two-stage Arabic template reader for isolated letters."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from wordsearch import backend
from wordsearch.config import ASPECT_WEIGHT
from wordsearch.detection.layout import get_cell_image
from wordsearch.recognition.segmentation import normalize_letter, soft_ink
from .marks import split_arabic_letter


ARABIC_LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"


# Map each letter to its body family and signed dot count.
families = ["ا", "بتثني", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "فق", "ك", "ل", "م", "ه", "و"]
dot_count = {ch: 0 for ch in ARABIC_LETTERS}
dot_count.update(dict.fromkeys("خذزضظغفن", 1))
dot_count.update({"ب": -1, "ج": -1, "ي": -2, "ت": 2, "ق": 2, "ث": 3, "ش": 3})


# Center one isolated letter in a white cell.
def draw_arabic_letter(letter, font, size):
    from PIL import Image, ImageDraw

    image = Image.new("L", (size, size), 255)
    x1, y1, x2, y2 = font.getbbox(letter)
    center = ((size - x1 - x2) // 2, (size - y1 - y2) // 2)
    ImageDraw.Draw(image).text(center, letter, font=font, fill=0)
    return np.array(image)

noto_dir = Path("/usr/share/fonts/truetype/noto")


def arabic_font_paths(bold=False):
    from matplotlib import get_data_path

    font_dir = Path(get_data_path()) / "fonts" / "ttf"
    paths = [font_dir / "DejaVuSans.ttf"]
    if bold:
        paths.append(font_dir / "DejaVuSans-Bold.ttf")
    for style in ("Sans", "Naskh", "Kufi"):
        for weight in (("Regular", "Bold") if bold else ("Regular",)):
            path = noto_dir / f"Noto{style}Arabic-{weight}.ttf"
            if path.is_file():
                paths.append(path)
    return paths


def body_features(body, dots):
    # Closed counters and horizontal mark position relative to the body.
    holes = cv2.connectedComponents((body == 0).astype(np.uint8), connectivity=4)[0] > 2
    x, _, w, _ = cv2.boundingRect(body)
    dx, _, dw, _ = cv2.boundingRect(dots)
    return holes, (dx + dw/2 - x) / max(w, 1) if dw else np.nan


def full_shape(cell):
    ink = soft_ink(cell[4:-4,4:-4])
    for plane in (ink, ink.T):
        plane[(plane > 20).mean(axis=1) > .85] = 0
    return normalize_letter((ink > .22*ink.max()).astype(np.uint8), ink)


def build_arabic_templates(sigmas=(.5, 1.25, 2), sizes=(24, 32, 40), bold=False):
    from PIL import ImageFont

    shapes, features, full = [], [], []
    fonts = [ImageFont.truetype(str(path), px) for path in arabic_font_paths(bold) for px in sizes]
    for ch in ARABIC_LETTERS:
        for font in fonts:
            tile = draw_arabic_letter(ch, font, 64)
            for sigma in sigmas:
                cell = cv2.GaussianBlur(tile, (0, 0), sigma)
                body, dots, _ = split_arabic_letter(cell)
                shapes.append(normalize_letter(body, body))
                features.append(body_features(body, dots))
                full.append(full_shape(cell))

    def stack(items):
        return np.array([s.ravel() for s, _ in items]), np.array([r for _, r in items])
    return stack(shapes), np.array(features).T, stack(full)


@lru_cache(maxsize=2)
def _templates(name):
    with backend.use_backend(name):
        return build_arabic_templates()


# Match the body first, then resolve its family by dots.
def _letter_scores(cell, templates=None):
    if templates is None:
        templates = _templates(backend.current_backend())
    (arabic_bank, arabic_ratios), (template_holes, mark_x), (full_bank, full_ratios) = templates
    body, dots, number = split_arabic_letter(cell)
    if not body.any():
        return np.zeros(len(ARABIC_LETTERS)), number

    shape, ratio = normalize_letter(body, body)
    scores = np.einsum("ij,j->i", arabic_bank, shape.ravel())
    scores -= ASPECT_WEIGHT * np.minimum(abs(np.log(ratio / arabic_ratios)), 2)
    holes, offset = body_features(body, dots)
    scores -= (.105 if holes else .04) * (template_holes != holes)
    scores -= .25 * np.nan_to_num(abs(mark_x - offset))
    scores = scores.reshape(len(ARABIC_LETTERS), -1).max(axis=1)
    # Share body evidence while preserving distinctive forms such as noon and ya.
    raw = dict(zip(ARABIC_LETTERS, scores))
    peaks = {group: max(raw[ch] for ch in group) for group in families}
    ranked = {}
    for group, peak in peaks.items():
        for ch in group:
            penalty = 0 if number is None or number == dot_count[ch] else .115
            ranked[ch] = float(.62 * peak + .38 * raw[ch] - penalty)
    # Check weak strokes lost during connected component segmentation.
    full, aspect = full_shape(cell)
    similarity = np.einsum("ij,j->i", full_bank, full.ravel())
    similarity -= .18 * np.minimum(2, abs(np.log(aspect / full_ratios)))
    weight = .72 if max(cv2.boundingRect(body)[2:]) < .2 * len(cell) else .55
    for ch, score in zip(ARABIC_LETTERS, similarity.reshape(len(ARABIC_LETTERS), -1).max(axis=1)):
        ranked[ch] = float((1-weight) * ranked[ch] + weight * score)
    return np.array([ranked[ch] for ch in ARABIC_LETTERS]), number


def _classify(scores, number):
    if not scores.any():
        return "?", 0.0, []
    ranked = dict(zip(ARABIC_LETTERS, scores.tolist()))
    order = sorted(ranked, key=ranked.get, reverse=True)
    letter = order[0]
    options = [{"letter": ch, "score": ranked[ch]} for ch in order[:3]]
    gap = ranked[letter] - ranked[order[1]]
    confidence = .68 * ranked[letter] + .30 * min(1, gap / .11)
    if number != dot_count[letter]:
        confidence *= .5
    return letter, float(np.clip(confidence, 0, .98)), options


def read_arabic_letter(cell, templates=None):
    scores, number = _letter_scores(cell, templates)
    return (*_classify(scores, number), number)


# Read all cells in image coordinates.
def score_board(board, size=64):
    shape = board.shape[0] // size, board.shape[1] // size
    scores = np.zeros((*shape, len(ARABIC_LETTERS)))
    dots = {}
    for pos in np.ndindex(shape):
        scores[pos], dots[pos] = _letter_scores(get_cell_image(board, *pos, size))
    return scores, dots


def classify_board(scores, dots):
    shape = scores.shape[:2]
    letters, confidence = np.full(shape, "?"), np.zeros(shape)
    options = {}
    for pos in np.ndindex(shape):
        letters[pos], confidence[pos], options[pos] = _classify(scores[pos], dots[pos])
    return letters, confidence, options


def read_arabic_cells(board, size=64):
    scores, dots = score_board(board, size)
    return (*classify_board(scores, dots), dots)
