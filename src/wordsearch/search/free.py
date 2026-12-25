"""B2: a word may turn. Each next letter is any of the 8 neighbours, no cell used twice."""
from wordsearch.detection.layout import cell_neighbors


def build_word_trie(words):
    # Shared prefixes (CAM, CAMERA) are stored once. The None key marks a complete word.
    root = {}
    for word in words:
        node = root
        for char in word:
            node = node.setdefault(char, {})
        node[None] = word
    return root


def search_free_paths(matrix, words):
    # Same result format as search_words, so the rest of the pipeline works unchanged.
    results = {word: {"found": False, "status": "not_found", "matches": []} for word in words}
    neighbors = cell_neighbors(*matrix.shape)
    path = []

    def visit(pos, node):
        branch = node.get(matrix[pos])
        if branch is None:  # no word continues with this letter: stop early
            return
        path.append(pos)

        if None in branch:
            word = branch[None]
            matches = results[word]["matches"]
            # A palindrome read backwards is the same path, so keep it once.
            if not (word == word[::-1] and any(path[::-1] == hit["cells"] for hit in matches)):
                matches.append({"start": path[0], "cells": path.copy()})
                results[word].update(found=True, status="exact")

        for nxt in neighbors[pos]:
            if nxt not in path:
                visit(nxt, branch)

        path.pop()  # backtrack

    root = build_word_trie(words)
    for start in neighbors:
        visit(start, root)
    return results
