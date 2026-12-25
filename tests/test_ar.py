from types import SimpleNamespace
from unittest import TestCase
import numpy as np
from wordsearch.ar.projection import project
from wordsearch.tracking.occlusion import occluded_cells


class OverlayTests(TestCase):
    def test_hidden_quarter(self):
        ink = np.zeros((160, 160), np.uint8)
        levels = np.full((10, 10), 230.)
        covered = levels.copy()
        covered[:5, :5] = 100
        mask = occluded_cells((ink, covered), (ink, levels))
        self.assertEqual(mask.sum(), 25)
        out = np.zeros((100, 100, 3), np.uint8)
        layer = np.full((100, 100, 4), 255, np.uint8)
        project(out, SimpleNamespace(occluded=mask, cell=10), layer,
                np.float32([[0, 0], [99, 0], [99, 99], [0, 99]]))
        self.assertFalse(out[:50, :50].any())
        self.assertTrue(out[50:].all())
        self.assertTrue(layer.all())

    def test_corner_badges_respect_occlusion(self):
        from wordsearch.ar.overlay import draw_corners

        quad = np.float32([[20, 20], [80, 20], [80, 80], [20, 80]])
        mask = np.zeros((10, 10), bool)
        mask[0, 0] = True
        for mirror in (False, True):
            out = np.zeros((101, 101, 3), np.uint8)
            draw_corners(out, quad, (4, 1, 2, 3), 101, mirror, mask)
            if mirror:
                out = out[:, ::-1]
            self.assertFalse(out[:50, :50].any())
            self.assertTrue(out[:50, 50:].any())
            self.assertTrue(out[50:, :50].any())
            self.assertTrue(out[50:, 50:].any())
