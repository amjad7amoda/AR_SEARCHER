from wordsearch.config import DIRECTIONS


def find_word(matrix, word):

    rows, cols = matrix.shape
    matches = []

    for r in range(rows):
        for c in range(cols):
            for direction, (dr, dc) in DIRECTIONS.items():

                end_r = r + (len(word) - 1) * dr
                end_c = c + (len(word) - 1) * dc

                if not (0 <= end_r < rows and 0 <= end_c < cols):
                    continue

                path = [(r + i * dr, c + i * dc) for i in range(len(word))]
                text = "".join(matrix[p] for p in path)

                if text == word:

                    if word == word[::-1]:
                        if any(path == hit["cells"] or path == hit["cells"][::-1]
                               for hit in matches):
                            continue

                    matches.append({
                        "start": (r, c),
                        "direction": direction,
                        "cells": path
                    })

    return matches
