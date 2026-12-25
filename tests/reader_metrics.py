"""Measure recognition independently of display and temporal voting."""
import json
from collections import Counter

import cv2
import numpy as np

from compare_notebook import LISTS, ROWS, cases
from wordsearch import solve_frame
from wordsearch.recognition.matching import match_grid, recognize_grid
from wordsearch.recognition.segmentation import prepare_cells
from wordsearch.recognition.templates import bank, template_ratios


def evaluate():
    confusion = Counter()
    errors = []
    top_three = 0
    without_aspect = 0
    for path, design in cases():
        if design not in ROWS or not path.name.startswith("photo_"):
            continue
        result = solve_frame(cv2.imread(str(path)), LISTS[design])
        answer = result["solution"]
        matrix = answer["matrix"]
        truth = np.array([list(r) for r in ROWS[design].split()])
        grid = result["grid"]
        shapes, ratios = prepare_cells(grid["ocr_warped"], *matrix.shape, grid["layout"]["cell"])
        k = answer["rotation"] // 90
        shapes = np.rot90(np.rot90(shapes, k), k, axes=(2, 3))
        scores = match_grid(shapes, np.rot90(ratios, k), bank, template_ratios, 0)
        plain = recognize_grid(scores, shapes)[0]
        without_aspect += int((plain == truth).sum())
        for pos in np.ndindex(truth.shape):
            expected, actual = truth[pos], matrix[pos]
            confusion[expected, actual] += 1
            options = "".join(x["letter"] for x in answer["candidates"][pos])
            top_three += int(expected in options)
            if actual != expected:
                errors.append(dict(image=path.name, cell=pos, expected=expected, candidates=options))
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ?"
    return dict(cells=sum(confusion.values()), with_aspect=sum(confusion[x,x] for x in labels),
                without_aspect=without_aspect, top_three=top_three, errors=errors,
                labels=labels, true_by_predicted=[[confusion[x,y] for y in labels] for x in labels])


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
