import runpy
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import cv2
from wordsearch.ar.live import run_ar_wordsearch


class IntegrationTests(TestCase):
    def test_camera_entry_point(self):
        for index, path, words, expected in [
            (0, next(Path("data/snapshots").glob("iriun_raw_179815382*.png")), "words.txt", "12/12"),
            (1, "data/images/example_1.png", "data/example_words.txt", "8/9"),
        ]:
            frame = cv2.imread(str(path))
            argv = ["ar_wordsearch", "--source", str(index), "--words", words]
            with patch.object(sys, "argv", argv), patch("cv2.VideoCapture") as capture, \
                    patch("cv2.imshow"), patch("cv2.destroyAllWindows"), patch("cv2.putText", wraps=cv2.putText) as put, \
                    patch("cv2.waitKey", side_effect=[ord("r"), ord("d")] + [1]*11 + [ord("q")]):
                capture.return_value.read.return_value = (True, frame)
                runpy.run_module("ar_wordsearch", run_name="__main__")
                capture.assert_called_once_with(index)
                capture.return_value.release.assert_called_once()
                self.assertTrue(any("Found " + expected in call.args[1] for call in put.call_args_list))

    def test_video(self):
        tracker, logs = run_ar_wordsearch("data/videos/test_video.mp4", "data/example_words.txt", display=False)
        self.assertTrue(any(row["state"] == "TRACK" for row in logs))
        self.assertEqual(tracker.results["CAMERA"]["status"], "exact")
