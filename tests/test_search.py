from unittest import TestCase
import numpy as np
from wordsearch.search.words import load_words, search_words


class SearchTests(TestCase):
    def test_intersections_and_repetition(self):
        matrix = np.array([list(r) for r in ["ABA", "BBB", "ABA"]])
        words = load_words(["aba", "ABA", "BBB", "DOG"])
        results = search_words(matrix, words)
        self.assertEqual(len(results["ABA"]["matches"]), 6)
        self.assertEqual(len(results["BBB"]["matches"]), 2)
        self.assertFalse(results["DOG"]["found"])

    def test_tolerant(self):
        matrix = np.array([list("CXMERX")])
        candidates = {(0, i): [dict(letter="X", score=.81), dict(letter="A", score=.8)]
                      for i in (1, 5)}
        for confidence, status in [(.65, "uncertain"), (.99, "not_found")]:
            result = search_words(matrix, ["CAMERA"], np.full(matrix.shape, confidence),
                                  np.zeros(matrix.shape), candidates)
            self.assertEqual(result["CAMERA"]["status"], status)
