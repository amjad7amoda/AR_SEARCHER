"""Optional desktop integration tests. Never open a physical camera."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import cv2

try:
    from PySide6.QtWidgets import QApplication, QFileDialog
except ImportError:
    raise unittest.SkipTest("Install the desktop extra")

from wordsearch import core
from wordsearch.ui.window import Window


@unittest.skipUnless(Path("data/images/example_1.png").exists(), "Example data required")
class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.w = Window()
        self.w.show()
        self.s = self.w.settings
        self.s.image.path.setText("data/images/example_1.png")
        self.s.file.path.setText("data/example_words.txt")

    def wait(self, condition):
        until = time.monotonic() + 60
        while not condition():
            self.assertLess(time.monotonic(), until, self.s.error.text())
            self.app.processEvents()
            time.sleep(.01)

    def tearDown(self):
        self.w.close()
        self.wait(lambda: self.w.worker is None)
        self.w.deleteLater()

    def test_validation(self):
        for mode, field, invalid in [(0, self.s.image, "data/videos/test_video.mp4"),
                                     (1, self.s.video, "data/images/example_1.png")]:
            self.s.mode.button(mode).click()
            for name in ("", "missing.mp4", invalid):
                field.path.setText(name)
                self.s.start.click()
                self.assertTrue(self.s.error.text())
                self.assertIsNone(self.w.worker)
        with patch("cv2.VideoCapture") as capture:
            self.s.mode.button(2).click()
            self.s.index.setValue(7)
            for i, index in enumerate((0, 1, 7)):
                self.s.device.button(i).click()
                self.assertEqual(self.s.session().source, index)
            self.s.file.path.setText("data/images/example_1.png")
            with self.assertRaises(ValueError):
                self.s.session()
            self.s.method.button(1).click()
            for text in ("", "Hi there", "abc1", "كلمات"):
                self.s.editor.setPlainText(text)
                with self.assertRaises(ValueError):
                    self.s.session()
            self.s.editor.setPlainText(" cat\nCAT\n\nDog")
            self.assertEqual(self.s.session().words, ["CAT", "DOG"])
            capture.assert_not_called()

    def test_corrupt_files(self):
        with TemporaryDirectory() as folder:
            for i, suffix in enumerate((".png", ".mp4")):
                path = Path(folder) / ("bad" + suffix)
                path.write_bytes(b"invalid")
                self.s.mode.button(i).click()
                self.s.inputs.currentWidget().path.setText(str(path))
                self.s.start.click()
                self.wait(lambda: self.w.worker is None)
                self.assertEqual(self.w.currentIndex(), 0)
                self.assertTrue(self.s.error.text())

    def test_manual_and_snapshot(self):
        self.s.backend.button(1).click()
        self.s.method.button(1).click()
        self.s.editor.setPlainText(Path("data/example_words.txt").read_text())
        with patch.object(core, "opening", wraps=core.opening) as opening:
            self.s.start.click()
            self.wait(lambda: self.w.worker is None)
            self.assertTrue(opening.called)
        self.assertEqual(self.w.view.state, "TRACK")
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "snapshot.png")
            with patch.object(QFileDialog, "exec", return_value=1), \
                    patch.object(QFileDialog, "selectedFiles", return_value=[path]):
                self.w.save.click()
            self.assertEqual(cv2.imread(path).shape, cv2.imread(self.s.image.path.text()).shape)

    def test_video(self):
        self.s.mode.button(1).click()
        self.s.video.path.setText("data/videos/test_video.mp4")
        self.s.start.click()
        self.wait(lambda: self.w.view is not None)
        self.w.pause.click()
        self.assertTrue(self.w.worker.paused.is_set())
        self.w.tabs.setCurrentIndex(2)
        self.w.analysis.stages.mode.button(2).click()
        self.wait(lambda: not self.w.analysis.stages.busy)
        self.assertIsNotNone(self.w.analysis.stages.canvas.image)
        self.assertIn("Source FPS", self.w.view.diagnostics.media)
        self.w.pause.click()
        previous = self.w.worker
        self.w.reset.click()
        self.wait(lambda: self.w.worker is not previous)
        self.wait(lambda: self.w.view is not None)
        self.w.stop.click()
        self.wait(lambda: self.w.worker is None)
        self.assertEqual(self.w.message.text(), "Stopped")
        self.w.finish("back")
        self.assertEqual(self.w.currentIndex(), 0)

    def test_camera_orientation_and_release(self):
        self.s.mode.button(2).click()
        image = cv2.imread("data/images/example_1.png")
        for index in (0, 1):
            with patch("cv2.VideoCapture") as capture:
                capture.return_value.read.return_value = (True, cv2.flip(image, 1) if not index else image)
                self.s.device.button(index).click()
                self.s.start.click()
                self.wait(lambda: self.w.view and self.w.view.state == "TRACK")
                self.assertEqual(self.w.view.statuses.count("exact"), 8)
                if index:
                    self.w.close()
                else:
                    self.w.finish("back")
                self.wait(lambda: self.w.worker is None)
                capture.assert_called_once_with(index)
                capture.return_value.release.assert_called_once()

    def test_analysis_tabs(self):
        w = self.w
        self.s.start.click()
        self.wait(lambda: w.worker is None)
        self.assertEqual(w.view.diagnostics.index, 12)
        w.words.setCurrentRow(0)
        self.assertIn("→", w.paths.text())
        w.tabs.setCurrentIndex(1)
        self.assertIn("example_1.png", w.analysis.media.toPlainText())
        w.tabs.setCurrentIndex(2)
        stages = w.analysis.stages
        for mode in range(7):
            stages.mode.button(mode).click()
            self.wait(lambda: not stages.busy)
            self.assertIsNotNone(stages.canvas.image)
        w.tabs.setCurrentIndex(3)
        grid = w.analysis.grid
        self.assertEqual(grid.cells.rowCount(), 10)
        grid.cells.setCurrentCell(1, 2)
        self.assertIn("R2 C3", grid.details.text())
        w.expand.click()
        self.assertTrue(w.canvas.isHidden())
        w.expand.click()
        w.hide_panel.click()
        self.assertTrue(w.analysis.isHidden())
        w.hide_panel.click()
        self.assertTrue(w.canvas.isVisible() and w.analysis.isVisible())
        w.tabs.setCurrentIndex(4)
        self.assertIn("TRACK", w.analysis.tracking.toPlainText())
        w.tabs.setCurrentIndex(5)
        for series in range(5):
            w.analysis.series.button(series).click()
            self.assertEqual(len(w.analysis.chart.values), 12)
            w.grab()
        self.assertEqual(w.view.diagnostics.timings["Total"][2], 12)
