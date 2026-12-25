"""Arabic word search on BGR images, with paths in the original cell coordinates."""
from pathlib import Path
import numpy as np

from wordsearch.search.words import search_words
from .detection import detect_arabic_grid
from .reader import ARABIC_LETTERS, score_board, classify_board


def load_arabic_words(source):
    """Read UTF-8 lines or an iterable, preserving spelling and input order."""
    lines = (Path(source).read_text(encoding="utf-8-sig").splitlines()
             if isinstance(source, (str, Path)) else source)
    words = list(dict.fromkeys(line.strip() for line in lines if line.strip()))
    if not words:
        raise ValueError("أدخل الكلمات أولاً، كل كلمة في سطر.")
    unsupported = sorted(set("".join(words)) - set(ARABIC_LETTERS))
    if unsupported:
        symbols = "، ".join(ch if not ch.isspace() else "مسافة" for ch in unsupported)
        raise ValueError(f"استخدم الحروف العربية الـ٢٨ فقط. رموز غير مدعومة: {symbols}")
    return words


def solve_arabic_frame(frame, words):
    """Solve a BGR image with an Arabic word file or iterable, like solve_frame."""
    words = load_arabic_words(words)
    grid, info = detect_arabic_grid(frame)
    solution = solve_arabic_grid(grid, words) if grid is not None else None
    return {"grid": grid, "detection": info, "solution": solution}


def solve_arabic_grid(grid, words):
    """Solve a detected board and map paths back to the original image cells."""
    board = grid["ocr_warped"] if "ocr_warped" in grid else grid["warped"]
    cm = grid["cell_map"]
    indices = np.arange(cm["n_rows"] * cm["n_cols"]).reshape(cm["n_rows"], cm["n_cols"])
    readings = []
    rotations = []
    for k in range(4):
        rotated = np.ascontiguousarray(np.rot90(board, k))
        scores, dots = score_board(rotated, cm["cell"])
        letters, conf, options = classify_board(scores, dots)
        results = search_words(letters, words, confidence=conf, candidates=options)
        found = sum(item["found"] for item in results.values())
        exact = sum(item["status"] == "exact" for item in results.values())
        score = (found, exact, float(conf.mean()))
        rotations.append((90 * k, found, exact, score[2]))
        readings.append({"rotation": 90 * k, "score": score, "matrix": letters, "confidence": conf,
                         "candidates": options, "scores": scores, "dots": dots, "words": results, "indices": np.rot90(indices, k)})

    # Accidental short words must not override a much clearer reading.
    strongest = max(row[3] for row in rotations)
    eligible = [r for r in readings if r["score"][2] >= strongest - .08]
    best = max(eligible, key=lambda r: r["score"])
    best["eligible_angles"] = [r["rotation"] for r in eligible]
    best["ambiguous"] = sum(r["score"][:2] == best["score"][:2] for r in eligible) > 1

    # Map paths back to the original photo.
    best["rotations"] = rotations
    for result in best["words"].values():
        for hit in result["matches"]:
            hit["original_cells"] = [divmod(int(best["indices"][p]), cm["n_cols"]) for p in hit["cells"]]
    return best
