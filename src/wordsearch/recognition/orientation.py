import numpy as np
from wordsearch.config import ASPECT_WEIGHT
from wordsearch.recognition.matching import match_grid
from wordsearch.recognition.matching import recognize_grid
from wordsearch.recognition.segmentation import prepare_cells
from wordsearch.recognition.templates import get_templates
from wordsearch.search.words import search_words


def solve_orientation(warped, n_rows, n_cols, cell_size, words, free=False):
    shapes, ratios = prepare_cells(warped, n_rows, n_cols, cell_size)
    original_indices = np.arange(n_rows * n_cols).reshape(n_rows, n_cols)
    best = None
    counts = []
    orientations = []

    for k in range(4):
        rotated_shapes = np.rot90(np.rot90(shapes, k), k, axes=(2, 3))
        rotated_ratios = np.rot90(ratios, k)
        if k % 2:
            rotated_ratios = 1 / rotated_ratios

        scores = match_grid(rotated_shapes, rotated_ratios, *get_templates(), ASPECT_WEIGHT)
        matrix, confidence, margins, candidates = recognize_grid(scores, rotated_shapes)
        results = search_words(matrix, words, confidence, margins, candidates, free)
        found = sum(result["status"] in ("exact", "uncertain") for result in results.values())
        exact = sum(result["status"] == "exact" for result in results.values())
        counts.append((found, exact))
        score = (found, exact, float(scores.max(axis=-1).mean()))
        orientations.append({"rotation": k * 90, "found": found, "exact": exact,
                             "uncertain": found - exact, "mean_similarity": score[2],
                             "found_words": [word for word, result in results.items()
                                             if result["status"] in ("exact", "uncertain")]})
        if best is None or score > best["score"]:
            best = {"rotation": k * 90, "score": score, "matrix": matrix,
                    "confidence": confidence, "margins": margins, "candidates": candidates,
                    "words": results, "indices": np.rot90(original_indices, k)}

    best["orientations"] = orientations
    best["ambiguous"] = counts.count(max(counts)) > 1 or best["score"][0] == 0
    for result in best["words"].values():
        for hit in result["matches"]:
            hit["original_cells"] = [divmod(int(best["indices"][pos]), n_cols) for pos in hit["cells"]]
    return best
