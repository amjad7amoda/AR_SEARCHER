"""Frame-level API. Callers own capture, orientation correction and presentation."""
from wordsearch.detection.pipeline import detect_grid
from wordsearch.recognition.pipeline import recognize_board
from wordsearch.search.words import load_words


def solve_frame(frame, words):
    """Solve a BGR frame once. Return geometry and diagnostics even on rejection."""
    words = load_words(words)
    grid, info = detect_grid(frame)
    solution = None
    if grid is not None:
        solution = recognize_board(grid["ocr_warped"], words, grid["layout"]["cell"])
    return {"grid": grid, "detection": info, "solution": solution}
