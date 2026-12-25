from pathlib import Path
from wordsearch.search.exact import find_word
from wordsearch.search.tolerant import find_word_tolerant
from wordsearch.search.free import search_free_paths


def load_words(path):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines() if isinstance(path, (str, Path)) else path
    words = [line.strip().upper() for line in lines if line.strip()]
    if not words or any(not word.isascii() or not word.isalpha() for word in words):
        raise ValueError("Expected one or more English words")
    return list(dict.fromkeys(words))


def search_words(matrix, words, confidence=None, margins=None, candidates=None, free=False):

    if free:  # B2 mode: turning words, exact letters only
        return search_free_paths(matrix, words)

    results = {}

    for word in words:

        matches = find_word(matrix, word)
        status = "exact" if matches else "not_found"

        if not matches and candidates is not None:
            possible = find_word_tolerant(matrix, word, confidence, margins, candidates)
            if len(possible) == 1:
                matches = possible
                status = "uncertain"
            elif len(possible) > 1:
                status = "ambiguous"

        results[word] = {"found": bool(matches), "status": status, "matches": matches}

    return results
