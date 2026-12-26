"""Optional desktop integration tests. Never open a physical camera."""
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import cv2

try:
    from PySide6.QtTest import QTest
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QFileDialog
except ImportError:
    raise unittest.SkipTest("Install the desktop extra")

from wordsearch import core
from wordsearch.ui.cameras import linux_cameras
from wordsearch.ui.window import Window


@unittest.skipUnless(Path("data/en_grids/example_1.png").exists(), "Example data required")
class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        scanner = patch("wordsearch.ui.settings.list_cameras", return_value=[(0, "Front"), (7, "USB")])
        self.scan = scanner.start()
        self.addCleanup(scanner.stop)
        self.w = Window()
        self.w.show()
        self.s = self.w.settings
        self.s.image.path.setText("data/en_grids/example_1.png")
        self.s.file.path.setText("data/words/example_words.txt")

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
                                     (1, self.s.video, "data/en_grids/example_1.png")]:
            self.s.mode.button(mode).click()
            for name in ("", "missing.mp4", invalid):
                field.path.setText(name)
                self.s.start.click()
                self.assertTrue(self.s.error.text())
                self.assertIsNone(self.w.worker)
        with patch("cv2.VideoCapture") as capture:
            self.s.mode.button(2).click()
            for i, index in enumerate((0, 7)):
                self.s.device.setCurrentIndex(i)
                self.assertEqual(self.s.session().source, index)
            self.s.file.path.setText("data/en_grids/example_1.png")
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

    def test_folder_filters_extensions_and_keeps_each_images_details(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            original = Path("data/en_grids/example_1.png")
            for name in ("a.png", "b.PNG", "excluded.jpg"):
                copyfile(original, root / name)
            (root / "unreadable.png").write_text("invalid")

            self.s.mode.button(3).click()
            with patch.object(QFileDialog, "getExistingDirectory", return_value=folder):
                self.s.browse_folder()
            self.s.extension.setCurrentIndex(self.s.extension.findData(".png"))
            self.s.start.click()
            self.wait(lambda: self.w.worker is None)

            self.assertEqual(self.w.gallery.count(), 3)
            self.assertTrue(all(not self.w.gallery.item(row).text() for row in range(3)))
            self.assertEqual(self.w.view.diagnostics.media["Source"], str(root / "a.png"))
            self.w.gallery.setCurrentRow(1)
            self.assertEqual(self.w.view.diagnostics.media["Source"], str(root / "b.PNG"))
            self.assertFalse(self.w.gallery.item(1).icon().isNull())
            self.assertNotIn("b.PNG", self.w.source.text())
            self.w.gallery.setCurrentRow(2)
            self.assertIsNone(self.w.view)
            self.assertFalse(self.w.save.isEnabled())
            self.w.gallery.setCurrentRow(0)
            self.assertTrue(self.w.view.diagnostics.results["CAMERA"]["found"])

    def test_linux_camera_nodes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for i, caps in [(10, ":capture:"), (11, ":"), (2, ":video_output:")]:
                node = root / f"video{i}"
                node.mkdir()
                (node / "name").write_text(f"Device {i}")
                (node / "dev").write_text(f"81:{i}")
                (root / f"c81:{i}").write_text(f"E:ID_V4L_CAPABILITIES={caps}")
            self.assertEqual(linux_cameras(root, root), [(2, "Device 2"), (10, "Device 10")])

    def test_refresh(self):
        with patch("cv2.VideoCapture") as capture:
            self.s.mode.button(2).click()
            self.s.device.setCurrentIndex(1)
            self.scan.return_value = [(7, "USB")]
            self.s.scan_button.click()
            self.assertEqual(self.s.session().source, 7)
            self.scan.return_value = []
            self.s.scan_button.click()
            self.s.start.click()
            self.assertTrue(self.s.error.text())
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
        self.s.editor.setPlainText(Path("data/words/example_words.txt").read_text())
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
        image = cv2.imread("data/en_grids/example_1.png")
        for index in (0, 7):
            with patch("cv2.VideoCapture") as capture:
                capture.return_value.read.return_value = (True, cv2.flip(image, 1) if not index else image)
                self.s.device.setCurrentIndex(self.s.device.findData(index))
                self.s.start.click()
                self.wait(lambda: self.w.view is not None)
                self.assertEqual(self.w.view.diagnostics.media["Horizontal flip"], "No")
                if not index:
                    QTest.keyClick(self.w, Qt.Key_U)
                    self.wait(lambda: self.w.view.diagnostics.media["Horizontal flip"] == "Yes")
                self.wait(lambda: self.w.view.state == "TRACK")
                self.w.pause.click()
                before = self.w.canvas.image
                QTest.keyClick(self.w, Qt.Key_M)
                self.wait(self.w.mirror.isChecked)
                self.assertNotEqual(before, self.w.canvas.image)
                self.w.mirror.click()
                self.assertEqual(before, self.w.canvas.image)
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
