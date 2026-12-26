from unittest import TestCase
import cv2
import numpy as np
from wordsearch import GridTracker, load_words


class TrackingTests(TestCase):
    def test_still_loss_and_reset(self):
        tracker = GridTracker(load_words("data/words/example_words.txt"))
        frame = cv2.imread("data/en_grids/example_1.png")
        states = [tracker.step(frame)["state"] for _ in range(16)]
        self.assertEqual(set(states), {"LOCK", "READ", "TRACK"})
        self.assertEqual(tracker.detections, 1)
        self.assertEqual(tracker.searches, 5)
        self.assertEqual(tracker.step(np.zeros_like(frame))["state"], "LOST")
        tracker.reset()
        self.assertIsNone(tracker.results)
        self.assertEqual(tracker.state.value, "SEARCH")

    def test_change_of_sheet(self):
        from wordsearch.evaluation.metrics import test_frame

        tracker = GridTracker(load_words("data/words/example_words.txt"))
        for path, size in [("example_1.png", 10), ("example_2.jpg", 12)]:
            frame = test_frame("data/en_grids/" + path)
            states = [tracker.step(frame)["state"] for _ in range(16)]
            self.assertEqual(states[-1], "TRACK")
            self.assertEqual(tracker.matrix.shape, (size, size))
        self.assertIn("LOST", states)

    def test_corner_numbers_follow_rotation_and_short_loss(self):
        from wordsearch import WordOverlay

        image = cv2.imread("data/en_grids/example_1.png")
        tracker = GridTracker(load_words("data/words/example_words.txt"))
        tracker.step(image)
        center = tracker.quad.mean(axis=0)
        scale = 240 / np.linalg.norm(tracker.quad - center, axis=1).max()
        tracker.reset()
        overlay = WordOverlay()
        for angle in range(0, 361, 3):
            transform = cv2.getRotationMatrix2D(tuple(map(float, center)), -angle, scale)
            transform[:, 2] += (320, 320) - center
            frame = cv2.warpAffine(image, transform, (640, 640), borderValue=(255, 255, 255))
            if angle == 90:
                blank = np.zeros_like(frame)
                self.assertEqual(tracker.step(blank)["state"], "LOST")
                self.assertFalse(overlay.draw(blank, tracker, 10)[:500].any())
            tracker.step(frame)
            if angle == 0:
                initial = tracker.quad.copy()
            rotation = cv2.getRotationMatrix2D((320, 320), -angle, 1)
            expected = cv2.transform(initial[None], rotation)[0]
            actual = tracker.quad[np.argsort(tracker.corner_ids)]
            self.assertLess(np.linalg.norm(actual - expected, axis=1).max(), 20, angle)
            if angle % 90 == 0:
                for mirror in (False, True):
                    view = overlay.draw(frame, tracker, 10, mirror=mirror)
                    for x, y in np.rint(actual).astype(int):
                        if mirror:
                            x = 639 - x
                        badge = view[y-10:y+11, x-10:x+11]
                        self.assertGreater(np.all(badge == (80, 48, 23), axis=2).sum(), 200)
                        self.assertTrue(np.any(np.all(badge[5:-5, 5:-5] > 230, axis=2)))
