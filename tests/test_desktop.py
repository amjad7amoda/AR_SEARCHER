"""Desktop checks without a display or camera."""
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from wordsearch.preprocessing.video_source import VideoSource
from wordsearch.ui.samples import samples
from wordsearch.ui.session import Worker, read_words
from wordsearch.ui.window import Window


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = Window()
        self.window.show()
        self.addCleanup(self.window.close)
        self.app.processEvents()

    def test_examples(self):
        for arabic in (False, True):
            with self.subTest(arabic=arabic):
                if arabic:
                    self.window.switch_language()
                form = self.window.settings
                self.assertEqual(len(form.examples), 2)
                _, image, words = next(samples(arabic))
                form.image.path.setText(image)
                form.method.button(0).click()
                form.file.path.setText(words)
                worker = Worker(form.session())
                worker.run()
                self.assertFalse(worker.error)
                self.assertIn("exact", worker.latest.statuses)
                self.assertFalse(worker.latest.selected_image(0).isNull())

    def test_drop_files_and_zoom(self):
        form = self.window.settings
        _, image, words = next(samples(False))
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(p) for p in (image, words)])
        event = QDropEvent(QPointF(), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        form.dropEvent(event)
        self.assertTrue(event.isAccepted())
        self.assertIn("CAMERA", form.session().words)
        self.assertFalse(form.drop.icon().isNull())
        canvas = self.window.canvas
        canvas.image = form.drop.icon().pixmap(80, 48).toImage()
        point = QPointF(20, 20)
        canvas.wheelEvent(QWheelEvent(point, point, QPoint(), QPoint(0, 120), Qt.NoButton,
                                      Qt.NoModifier, Qt.NoScrollPhase, False))
        self.assertGreater(canvas.zoom, 1)
        canvas.reset_zoom()
        self.assertEqual(canvas.zoom, 1)

    def test_local_files(self):
        with tempfile.TemporaryDirectory() as folder:
            _, media, _ = next(samples(False))
            path = Path(folder) / "صورة 1.png"
            path.write_bytes(Path(media).read_bytes())
            self.assertTrue(VideoSource(path).read()[0])
            self.assertTrue(VideoSource(folder, extension=".png").read()[0])
            file = Path(folder) / "words.txt"
            file.write_text("Test\nTEST\n", encoding="utf-8-sig")
            self.assertEqual(read_words(file), ["TEST"])
            file.write_bytes(b"\xff")
            with self.assertRaisesRegex(ValueError, "UTF-8"):
                read_words(file, arabic=True)

    def test_invalid_input_and_resizing(self):
        form = self.window.settings
        form.start.click()
        self.assertTrue(form.error.text())
        self.assertIsNone(self.window.worker)
        form.editor.setPlainText("BAD 123")
        form.refresh()
        self.assertIn("Line 1", form.error.text())
        form.editor.clear()
        form.refresh()
        scroll = self.window.widget(0)
        for width, scrollable in [(760, True), (1200, False)]:
            self.window.resize(width, 820)
            for _ in range(5):
                self.app.processEvents()
            self.assertEqual(scroll.verticalScrollBar().maximum() > 0, scrollable)
