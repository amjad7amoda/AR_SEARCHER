from contextlib import ExitStack, redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from wordsearch import backend, core, use_backend
from wordsearch.ar.live import run_ar_wordsearch
from wordsearch.evaluation.metrics import compare_images


class GeometryTests(TestCase):
    def test_normalization_and_dlt(self):
        src = np.float32([[2, 1], [41, 5], [45, 37], [0, 29]])
        dst = np.float32([[0, 0], [30, 0], [30, 20], [0, 20]])
        points, transform = core.normalize_points(src)
        np.testing.assert_allclose(points.mean(0), 0, atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(points, axis=1).mean(), np.sqrt(2))
        np.testing.assert_allclose(core.transform_points(src, transform), points)
        expected = cv2.getPerspectiveTransform(src, dst)
        for fn in (core.compute_homography_dlt, core.compute_homography):
            np.testing.assert_allclose(fn(src, dst), expected, atol=1e-10)
        with self.assertRaises(ValueError):
            core.compute_homography(src[:3], dst[:3])
        with self.assertRaises(ValueError):
            core.normalize_points(np.ones((4, 2)))

    def test_ransac(self):
        src = np.random.default_rng(42).uniform(0, 200, (24, 2))
        dst = src + [12, -6]
        dst[-4:] += [90, 100]
        h, mask = core.compute_homography_ransac(src, dst, seed=3)
        np.testing.assert_array_equal(mask, np.arange(len(src)) < 20)
        np.testing.assert_allclose(core.transform_points(src[mask], h), dst[mask], atol=1e-8)
        np.testing.assert_allclose(core.compute_homography(src, dst, True, seed=3), h)
        with use_backend("manual"):
            self.assertEqual(backend.estimate_motion(np.ones((5, 2)), dst[:5], 2), (None, None))

    def test_bilinear_and_borders(self):
        image = np.arange(30, dtype=np.uint8).reshape(5, 6)
        shift = np.array([[1., 0, .5], [0, 1, .5], [0, 0, 1]])
        raw = core.inverse_warp_bilinear(image, shift, 6, 5)
        self.assertEqual(raw[1, 1], 3)  # Notebook truncates 3.5.
        self.assertFalse(raw[0].any())
        for data in (image, np.dstack([image]*3), np.dstack([image]*4)):
            with use_backend("manual"):
                actual = backend.warp(data, shift, (6, 5))
            expected = cv2.warpPerspective(data, shift, (6, 5))
            with redirect_stdout(StringIO()):
                error = compare_images(actual, expected)
            # OpenCV builds differ on ties. The pipeline rounds to even.
            self.assertLessEqual(error.max(), 1)
            self.assertTrue(np.all(actual[1, 2] == 4))
            with use_backend("manual"):
                np.testing.assert_array_equal(backend.warp(data, np.eye(3), (6, 5)), data)


class PixelTests(TestCase):
    def test_ncc(self):
        img = np.random.default_rng(0).random((20, 25), dtype=np.float32)
        template = img[2:7, 3:10]
        expected = cv2.matchTemplate(img, template, cv2.TM_CCORR_NORMED)
        np.testing.assert_allclose(core.ncc(img, template), expected, atol=1e-6)
        self.assertFalse(core.ncc(img, np.zeros_like(template)).any())
        with self.assertRaises(ValueError):
            core.ncc(template, img)

    def test_morphology(self):
        img = np.random.default_rng(0).integers(0, 256, (12, 14), dtype=np.uint8)
        for kernel in [np.ones((2, 4), np.uint8), np.uint8([[0, 1, 0], [1, 1, 1], [0, 1, 0]])]:
            self.assertEqual(core.active_neighbors(img, kernel, True).shape[-1], kernel.sum())
            for fn, op in [(core.erosion, cv2.MORPH_ERODE), (core.dilation, cv2.MORPH_DILATE),
                           (core.opening, cv2.MORPH_OPEN), (core.closing, cv2.MORPH_CLOSE)]:
                np.testing.assert_array_equal(fn(img, kernel), cv2.morphologyEx(img, op, kernel))
        with self.assertRaises(ValueError):
            core.erosion(img, np.zeros((2, 2)))

    def test_component_labels_and_boxes(self):
        for img in (np.eye(5), np.ones((5, 6)), np.zeros((4, 3)), np.eye(6)[::-1]):
            img = np.uint8(img)
            for k in (4, 8):
                count, labels = core.connected_components(img, k)
                n, ref = cv2.connectedComponents(img, connectivity=k)
                self.assertEqual(count, n)
                np.testing.assert_array_equal(core.ordered_labels(labels), core.ordered_labels(ref))
            with use_backend("manual"):
                _, stats = backend.component_stats(img)
            np.testing.assert_array_equal(stats, cv2.connectedComponentsWithStats(img)[2])


class PipelineTests(TestCase):
    def test_manual_without_opencv_equivalents(self):
        forbidden = ("getPerspectiveTransform", "findHomography", "perspectiveTransform",
                     "warpPerspective", "gemm", "matchTemplate", "morphologyEx", "erode",
                     "dilate", "connectedComponents", "connectedComponentsWithStats")
        with ExitStack() as stack:
            stack.enter_context(use_backend("manual"))
            for name in forbidden:
                stack.enter_context(patch.object(cv2, name, side_effect=AssertionError(name)))
            tracker, logs = run_ar_wordsearch("data/en_grids/example_1.png", "data/words/example_words.txt",
                                              display=False, max_frames=9)
            self.assertEqual(logs[-1]["state"], "TRACK")
            self.assertEqual(sum(r["found"] for r in tracker.results.values()), 8)
            self.assertFalse(tracker.results["ROBOT"]["found"])
            with use_backend("opencv"):
                self.assertEqual(backend.current_backend(), "opencv")
            self.assertEqual(backend.current_backend(), "manual")
        self.assertEqual(backend.current_backend(), "opencv")
        with self.assertRaises(ValueError), use_backend("unknown"):
            pass
