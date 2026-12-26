from unittest import TestCase
import numpy as np
from wordsearch.preprocessing.pipeline import prepare_frame
from wordsearch.preprocessing.thresholding import threshold_cell
from wordsearch.preprocessing.video_source import VideoSource


class SourceTests(TestCase):
    def test_folder(self):
        stream = VideoSource("data/test_detection/negative")
        try:
            ok, frame = stream.read()
            self.assertTrue(ok)
            full, small = prepare_frame(frame)
            self.assertEqual(full.shape, frame.shape[:2])
            self.assertLessEqual(max(small.shape), 640)
        finally:
            stream.release()

    def test_binary(self):
        gray = np.arange(256, dtype=np.uint8).reshape(16, 16)
        for method in ("adaptive", "otsu"):
            self.assertTrue(set(np.unique(threshold_cell(gray, method))) <= {0, 255})
