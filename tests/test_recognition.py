from unittest import TestCase
import cv2
import numpy as np
from wordsearch import solve_frame


class RecognitionTests(TestCase):
    def test_orientations(self):
        frame = cv2.imread("data/en_grids/example_1.png")
        for k in range(4):
            answer = solve_frame(np.rot90(frame, k), "data/words/example_words.txt")["solution"]
            self.assertEqual(answer["matrix"].shape, (10, 10))
            self.assertEqual(len(answer["candidates"][0, 0]), 3)
            self.assertEqual(answer["score"][:2], (8, 8))
            self.assertFalse(answer["words"]["ROBOT"]["found"])
