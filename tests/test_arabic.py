"""Arabic API and shared desktop regression tests, without a camera."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from wordsearch import load_arabic_words, solve_arabic_frame
from wordsearch.arabic import ARABIC_LETTERS, solve_arabic_grid

try:
    import PIL
    import matplotlib
except ImportError:
    raise unittest.SkipTest("Install the arabic extra")

try:
    from PySide6.QtWidgets import QApplication, QFileDialog
    from wordsearch.ui.window import Window
except ImportError:
    QApplication = None


class ArabicTests(unittest.TestCase):
    def test_words(self):
        self.assertEqual(len(set(ARABIC_LETTERS)), 28)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "كلمات.txt"
            path.write_text("حصان\n غزال \n\nحصان", encoding="utf-8-sig")
            self.assertEqual(load_arabic_words(path), ["حصان", "غزال"])
        for bad in ([], ["ة"], ["أ"], ["ء"], ["A"], ["باب بيت"]):
            with self.assertRaises(ValueError):
                load_arabic_words(bad)

    def test_evaluation(self):
        from wordsearch.evaluation.arabic import compare_readers, dot_visibility
        from wordsearch.arabic.reader import arabic_font_paths, draw_arabic_letter
        from PIL import ImageFont
        font = ImageFont.truetype(str(arabic_font_paths()[0]), 40)
        cells = [draw_arabic_letter(ch, font, 64) for ch in "بت"]
        report = dot_visibility(cells, list("بت"), min_size=64)
        self.assertEqual(report["stable_from"], 64)
        counts = compare_readers(list("بت"), list("ب?"), list("AB"), list("AA"))
        self.assertEqual(counts["arabic"].shape, (28, 29))
        self.assertEqual(counts["arabic"][:, -1].sum(), 1)
        self.assertEqual(counts["english"][1, 0], 1)

    def test_blank(self):
        result = solve_arabic_frame(np.full((300, 300, 3), 255, np.uint8), ["قلم"])
        self.assertIsNone(result["solution"])
        self.assertIsNotNone(result["detection"]["reason"])

    @unittest.skipUnless(Path("data/ar_grids/arabic_grid.png").is_file(), "Sample required")
    def test_orientation_and_paths(self):
        words = "حاسوب بكسل مرشح نقاط شبكات حروف تصوير خطوط غزال".split()
        result = solve_arabic_frame(cv2.imread("data/ar_grids/arabic_grid.png"), words)
        grid = result["grid"]
        for turn in range(4):
            rotated = dict(grid, ocr_warped=np.rot90(grid["ocr_warped"], turn))
            answer = solve_arabic_grid(rotated, words)
            self.assertEqual(answer["rotation"], (-turn * 90) % 360)
            self.assertFalse(answer["words"]["غزال"]["found"])
            self.assertEqual(answer["score"][:2], (8, 8))
            directions = set()
            matrix = np.rot90(answer["matrix"], turn)
            for word, item in answer["words"].items():
                for hit in item["matches"]:
                    directions.add(hit["direction"])
                    self.assertEqual("".join(matrix[p] for p in hit["original_cells"]), word)
            self.assertEqual(len(directions), 8)

    @unittest.skipUnless(Path("data/ar_grids/image.png").is_file(), "Faint grid required")
    def test_faint_lines(self):
        result = solve_arabic_frame(cv2.imread("data/ar_grids/image.png"), ["حفيد", "جد"])
        self.assertEqual(result["solution"]["matrix"].shape, (10, 10))
        self.assertEqual(result["solution"]["score"][1], 2)

    @unittest.skipUnless(Path("data/ar_grids/2.png").is_file(), "Vocabulary image required")
    def test_absent_words_do_not_flip_board(self):
        result = solve_arabic_frame(cv2.imread("data/ar_grids/2.png"), ["عمه", "تيته"])
        self.assertEqual(result["solution"]["rotation"], 0)
        self.assertEqual(result["solution"]["score"][0], 0)


@unittest.skipUnless(QApplication and Path("data/ar_grids/1.png").is_file()
                     and Path("data/ar_grids/2.png").is_file(), "Desktop extra and images required")
class ArabicDesktopTests(unittest.TestCase):
    def setUp(self):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        self.app = QApplication.instance() or QApplication([])
        self.w = Window()
        self.w.show()
        self.w.language.click()

    def wait(self, ready):
        deadline = time.monotonic() + 40
        while not ready():
            self.assertLess(time.monotonic(), deadline, self.w.settings.error.text())
            self.app.processEvents()
            time.sleep(.01)

    def tearDown(self):
        self.w.close()
        self.wait(lambda: self.w.worker is None)
        self.w.deleteLater()

    def test_examples_and_switch(self):
        w = self.w
        self.assertTrue(w.settings.arabic)
        w.settings.examples[0].click()
        self.wait(lambda: w.worker is None)
        self.assertEqual(w.view.statuses.count("exact"), 10)
        before = w.canvas.image
        w.words.setCurrentRow(0)
        self.assertNotEqual(before, w.canvas.image)
        self.assertIn("→", w.paths.text())
        w.all_paths.click()
        self.assertEqual(before, w.canvas.image)
        for tab in range(6):
            w.tabs.setCurrentIndex(tab)
            self.assertEqual(w.analysis.currentIndex(), tab)
            if tab == 2:
                stages = w.analysis.stages
                stages.mode.button(6).click()
                self.wait(lambda: not stages.busy)
                self.assertIsNotNone(stages.canvas.image)
        grid = w.analysis.grid.cells
        self.assertEqual((grid.rowCount(), grid.columnCount()), (12, 11))
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "حل.png")
            with patch.object(QFileDialog, "exec", return_value=1), \
                    patch.object(QFileDialog, "selectedFiles", return_value=[path]):
                w.save.click()
            self.assertEqual(cv2.imread(path).shape, cv2.imread("data/ar_grids/1.png").shape)
        w.switch_view.click()
        self.assertFalse(w.arabic)
        w.settings.editor.setPlainText("HELLO")
        w.language.click()
        self.assertEqual(w.settings.image.path.text(), "data/ar_grids/1.png")
        w.settings.method.button(1).click()
        w.settings.editor.setPlainText("أخت")
        w.settings.start.click()
        self.assertTrue(w.settings.error.text())
        w.settings.examples[1].click()
        self.wait(lambda: w.worker is None)
        self.assertEqual(w.view.statuses.count("exact"), 7)
        w.switch_view.click()
        self.assertEqual(w.settings.editor.toPlainText(), "HELLO")
        w.settings.examples[0].click()
        self.wait(lambda: w.worker is None)
        self.assertEqual(w.view.statuses.count("exact"), 8)

    def test_video_and_manual_reader(self):
        w, s = self.w, self.w.settings
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "board.avi")
            frame = cv2.imread("data/ar_grids/1.png")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, frame.shape[1::-1])
            try:
                self.assertTrue(writer.isOpened())
                for _ in range(16):
                    writer.write(frame)
            finally:
                writer.release()
            s.mode.button(1).click()
            s.video.path.setText(path)
            s.file.path.setText("data/words/arabic_animals.txt")
            s.backend.button(1).click()
            s.start.click()
            self.wait(lambda: w.view is not None)
            w.pause.click()
            self.assertTrue(w.worker.paused.is_set())
            w.pause.click()
            self.wait(lambda: w.worker is None)
            self.assertEqual(w.view.state, "TRACK")
            self.assertEqual(w.view.statuses.count("exact"), 10)

    def test_switch_releases_mock_camera(self):
        w, s = self.w, self.w.settings
        with patch("wordsearch.ui.settings.list_cameras", return_value=[(5, "USB")]):
            s.mode.button(2).click()
        s.method.button(1).click()
        s.editor.setPlainText(Path("data/words/arabic_animals.txt").read_text(encoding="utf-8"))
        frame = cv2.imread("data/ar_grids/1.png")
        with patch("cv2.VideoCapture") as capture:
            capture.return_value.read.return_value = (True, cv2.flip(frame, 1))
            s.start.click()
            w.correct.click()
            self.wait(lambda: w.view and w.view.diagnostics.media["Horizontal flip"] == "Yes"
                      and w.view.state == "TRACK")
            self.assertEqual(w.view.statuses.count("exact"), 10)
            w.switch_view.click()
            self.wait(lambda: w.worker is None)
            capture.return_value.release.assert_called_once()
            self.assertFalse(w.arabic)
            self.assertEqual(w.currentIndex(), 0)
