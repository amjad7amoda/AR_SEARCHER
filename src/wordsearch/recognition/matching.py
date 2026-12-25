from wordsearch import backend
import numpy as np
from wordsearch.config import ALPHABET


def match_letter(letter, template):
    return float(np.sum(letter * template))


def match_grid(normalized_cells, ratios, bank, template_ratios, aspect_weight=0.14):
    letters = np.ascontiguousarray(normalized_cells.reshape(-1, 24 * 24), dtype=np.float32)
    scores = backend.template_scores(letters, bank)
    if aspect_weight:
        difference = np.abs(np.log(ratios.reshape(-1, 1) / template_ratios))
        scores -= aspect_weight * np.minimum(difference, 2)
    return scores.reshape(*ratios.shape, 26, -1).max(axis=-1)


def recognize_grid(scores, normalized_cells):
    empty = np.linalg.norm(normalized_cells, axis=(-2, -1)) == 0
    return classify_scores(scores, empty)


def classify_scores(scores, empty):
    ids = np.argsort(-scores, axis=-1)[..., :3]
    values = np.take_along_axis(scores, ids, axis=-1)
    candidates = np.array(list(ALPHABET))[ids]
    margin = values[..., 0] - values[..., 1]
    confidence = np.clip(0.65 * values[..., 0] + 3.5 * margin, 0, 1)

    candidates[empty] = "?"
    values[empty] = 0
    confidence[empty] = 0
    margin[empty] = 0
    matrix = candidates[..., 0].copy()
    candidate_map = {}
    for pos in np.ndindex(matrix.shape):
        candidate_map[pos] = [] if empty[pos] else [
            {"letter": char, "score": float(score)}
            for char, score in zip(candidates[pos], values[pos])
        ]
    return matrix, confidence, margin, candidate_map
