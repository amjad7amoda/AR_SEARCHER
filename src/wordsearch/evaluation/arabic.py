"""B1 measurements on labelled samples. Recognition never imports references."""
import cv2
import numpy as np

from wordsearch.arabic.reader import ARABIC_LETTERS, dot_count, read_arabic_letter
from wordsearch.config import ALPHABET


def confusion_matrix(truth, predicted, alphabet=ARABIC_LETTERS):
    """Actual rows, predicted columns, plus a final column for unreadable cells."""
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if truth.shape != predicted.shape:
        raise ValueError("Reference and prediction must have matching shapes")
    counts = np.zeros((len(alphabet), len(alphabet) + 1), dtype=int)
    for actual, read in zip(truth.flat, predicted.flat):
        counts[alphabet.index(actual), (alphabet + "?").index(read)] += 1
    return counts


def compare_readers(arabic_truth, arabic_prediction, english_truth, english_prediction):
    """Compare two independently read boards, retaining each alphabet's ordering."""
    return {
        "arabic": confusion_matrix(arabic_truth, arabic_prediction),
        "english": confusion_matrix(english_truth, english_prediction, ALPHABET),
    }


def dot_visibility(cells, truth, sigma=0, min_size=12):
    """Measure signed marks and letters on 64px grayscale cells in reference order."""
    truth = np.asarray(truth)
    if len(cells) != truth.size or not 1 <= min_size <= 64 or sigma < 0:
        raise ValueError("Check cell count, minimum size (1–64) and non-negative blur")
    pairs = [(cell, ch) for cell, ch in zip(cells, truth.flat) if dot_count.get(ch)]
    if not pairs:
        raise ValueError("At least one supported dotted letter is required")
    measurements = {}
    for size in range(64, min_size - 1, -1):
        marks = letters = 0
        for cell, ch in pairs:
            small = cv2.resize(cell, (size, size), interpolation=cv2.INTER_AREA)
            if sigma:
                small = cv2.GaussianBlur(small, (0, 0), sigma)
            read, _, _, dots = read_arabic_letter(cv2.resize(small, (64, 64)))
            marks += dots == dot_count[ch]
            letters += read == ch
        measurements[size] = {"marks": marks, "letters": letters}
    passed = [size for size, row in measurements.items() if row["marks"] == len(pairs)]
    stable = max(measurements.keys() - set(passed), default=min_size - 1) + 1
    return {"total": len(pairs), "by_size": measurements, "smallest": min(passed, default=None),
            "stable_from": stable if stable <= 64 else None}
