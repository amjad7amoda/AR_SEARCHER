from unittest import TestCase
import cv2
import numpy as np
from wordsearch import GridTracker, load_words


class TrackingTests(TestCase):
    def test_still_loss_and_reset(self):
        tracker = GridTracker(load_words("data/example_words.txt"))
        frame = cv2.imread("data/images/example_1.png")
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

        tracker = GridTracker(load_words("data/example_words.txt"))
        for path, size in [("example_1.png", 10), ("example_2.jpg", 12)]:
            frame = test_frame("data/images/" + path)
            states = [tracker.step(frame)["state"] for _ in range(16)]
            self.assertEqual(states[-1], "TRACK")
            self.assertEqual(tracker.matrix.shape, (size, size))
        self.assertIn("LOST", states)
