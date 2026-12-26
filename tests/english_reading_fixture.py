"""Printed English reference boards and reading measurements shared by the tests."""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from wordsearch import load_words, solve_frame
from wordsearch.recognition.matching import match_grid, recognize_grid
from wordsearch.recognition.segmentation import prepare_cells
from wordsearch.recognition.templates import get_templates

DATA = Path("data/test_detection/positive")
ROWS = {
    "easy": "CATBOOKT HAPPYDOG SUNTREEN FAMILYOW TABLEMOO COMBRAIN LIGHTHOM PENHOUSE",
    "nature": "RXPEERTYYIG RSTREAMSSPQ AYBIRDFEIZI ILNGEWYSALL NFKTFMJODZA MRUSAKCRGAV LEREGARDENE FTIRREWOLFN BTVOZAIYQND EUEFEHXMPBE DBRXAJYUDHR",
    "reading": "YEOPOETRYNL RLAKYZYNJWA AGURRVPOKJN RSTAOLAVCNR BKHMTRGEHOU IXOKSVELAIO LXROCLSWPTJ EHBODSKKTCR BLXBUWOXEIV QAIXBPOBRFL READRMBSEOA",
    "example": "ELSBKQGBCN NGCHCERNBS DHDUUSRBSS MBHEBRMNEJ CAMERAROEN PERDTESIJL IRVRTFDSSS XUILGLDIRW EXICSBTVGP LFVRRENROC",
}
LISTS = {
    "easy": "CAT BOOK HAPPY DOG SUN TREE LIGHT PEN".split(),
    **{design: load_words(f"data/words/{design}.txt") for design in ("nature", "reading", "example")},
}


def reference_paths(board, word):
    paths = set()
    rows, cols = board.shape
    for r, c in np.ndindex(board.shape):
        for dr, dc in ((0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1)):
            path = tuple((r+i*dr,c+i*dc) for i in range(len(word)))
            if all(0 <= y < rows and 0 <= x < cols and board[y,x] == ch
                   for (y,x), ch in zip(path,word)):
                paths.add(path)
    return paths


def measure_english_reading():
    cases = []
    for n, design in enumerate(("easy","easy","reading","reading","example","nature","nature","nature"), 2):
        path, = DATA.glob(f"photo_{n}_*.jpg")
        cases.append((path, design))
    cases.append((DATA / "Screenshot (299).png", "example"))

    confusion, errors, images = Counter(), [], []
    for path, design in cases:
        truth = np.array([list(row) for row in ROWS[design].split()])
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(path)
        result = solve_frame(frame, LISTS[design])
        grid, answer = result["grid"], result["solution"]
        if answer is None or answer["matrix"].shape != truth.shape:
            raise ValueError(f"Cannot align the printed grid with the reading in {path}")
        matrix = answer["matrix"]
        shapes, ratios = prepare_cells(grid["ocr_warped"], *truth.shape, grid["layout"]["cell"])
        k = answer["rotation"] // 90
        shapes = np.rot90(np.rot90(shapes, k), k, axes=(2, 3))
        scores = match_grid(shapes, np.rot90(ratios, k), *get_templates(), aspect_weight=0)
        plain = recognize_grid(scores, shapes)[0]

        top3 = 0
        for pos in np.ndindex(truth.shape):
            expected, actual = truth[pos], matrix[pos]
            confusion[expected, actual] += 1
            options = [opt["letter"] for opt in answer["candidates"][pos]]
            top3 += expected in options
            if expected != actual:
                errors.append(dict(image=path.name, row=pos[0]+1, col=pos[1]+1,
                                   expected=expected, actual=actual, candidates=options,
                                   confidence=round(float(answer["confidence"][pos]), 3), plain=plain[pos]))

        word_counts, details = Counter(), {}
        for word, entry in answer["words"].items():
            reference = reference_paths(truth, word)
            hits = [tuple(hit["cells"]) for hit in entry["matches"]]
            valid = sum(hit in reference for hit in hits)
            wrong = len(hits) - valid
            word_counts["present" if reference else "absent"] += 1
            if valid:
                word_counts[entry["status"]] += 1
            elif reference:
                word_counts["missed"] += 1
            word_counts["wrong_paths"] += wrong
            details[word] = dict(present=bool(reference), status=entry["status"],
                                 valid_paths=valid, wrong_paths=wrong)
        images.append(dict(image=path.name, cells=truth.size, correct=int((matrix == truth).sum()),
                           plain=int((plain == truth).sum()), top3=top3, words=dict(word_counts), details=details))
    return images, errors, confusion
