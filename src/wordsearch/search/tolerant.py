import numpy as np
from wordsearch.config import DIRECTIONS


def find_word_tolerant(matrix, word, confidence, margins, candidates):
    rows, cols = matrix.shape
    for budget in (1, 2):
        if len(word) < 2 + 2 * budget:
            break
        matches = []
        seen = set()
        for r, c in np.ndindex(matrix.shape):
            for direction, (dr, dc) in DIRECTIONS.items():

                end_r, end_c = r + (len(word) - 1) * dr, c + (len(word) - 1) * dc
                if not (0 <= end_r < rows and 0 <= end_c < cols):
                    continue
                path = tuple((r + i * dr, c + i * dc) for i in range(len(word)))
                if path in seen:
                    continue
                changes = []

                for pos, char in zip(path, word):

                    if matrix[pos] == char:
                        continue

                    # If the current cell is a wildcard or we've exceeded the budget, break.    
                    if matrix[pos] == "?" or len(changes) >= budget or confidence[pos] > 0.81:
                        break

                    options = candidates.get(pos, [])
                    alternative = next((item for item in options[1:3] if item["letter"] == char), None)
                    if alternative is None or alternative["score"] < 0.76 or options[0]["score"] - alternative["score"] > 0.056:
                        break
                    changes.append((pos, matrix[pos], char))
                else:
                    if changes:
                        matches.append({"start": path[0], "direction": direction, "cells": list(path), "changes": changes})
                        seen.add(path)
                        if word == word[::-1]:
                            seen.add(path[::-1])
        if matches:
            return matches
    return []
