from unittest import TestCase
import cv2
import numpy as np
from wordsearch.detection.pipeline import detect_grid


class DetectionTests(TestCase):
    def test_neighbors_and_inverse(self):
        grid, _ = detect_grid(cv2.imread("data/en_grids/example_1.png"))
        neighbors = grid["cell_map"]["neighbors"]
        self.assertEqual(len(neighbors[0, 0]), 3)
        self.assertEqual(len(neighbors[2, 2]), 8)
        np.testing.assert_allclose(grid["H"] @ grid["H_inv"], np.eye(3), atol=1e-6)

    def test_blank(self):
        self.assertIsNone(detect_grid(np.full((480, 640, 3), 255, np.uint8))[0])
