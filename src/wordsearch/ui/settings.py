from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QBoxLayout, QHBoxLayout, QListWidget, QPlainTextEdit, QSpinBox, QStackedWidget,
    QVBoxLayout, QWidget,
)

from .session import IMAGES, VIDEOS, Session, media_path, read_words
from .widgets import Picker, button, card, choices, label


class Settings(QWidget):
    def __init__(self, start):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(18)
        layout.addWidget(label("New search", "title"))
        self.columns = columns = QHBoxLayout()
        columns.setSpacing(18)
        layout.addLayout(columns, 1)
        left = QVBoxLayout()
        columns.addLayout(left, 1)
        source = card(left, "Source")
        self.mode = choices(source, "Image", "Video", "Live camera")
        self.inputs = QStackedWidget()
        source.addWidget(self.inputs)
        self.image = Picker("Image", IMAGES)
        self.video = Picker("Video", VIDEOS)
        self.inputs.addWidget(self.image)
        self.inputs.addWidget(self.video)
        camera = QWidget()
        row = QHBoxLayout(camera)
        row.setContentsMargins(0, 0, 0, 0)
        self.device = choices(row, "Iriun · 0", "Acer · 1", "Other")
        self.index = QSpinBox()
        self.index.setRange(2, 999)
        self.index.setEnabled(False)
        self.device.button(2).toggled.connect(self.index.setEnabled)
        row.addWidget(self.index)
        self.inputs.addWidget(camera)
        self.inputs.setFixedHeight(48)
        self.hint = label("")
        self.hint.setWordWrap(True)
        source.addWidget(self.hint)
        source.addStretch()
        self.mode.idClicked.connect(self.inputs.setCurrentIndex)
        self.mode.idClicked.connect(self.describe)
        self.device.idClicked.connect(self.describe)
        for picker in (self.image, self.video):
            picker.path.textChanged.connect(self.describe)
        self.describe()

        backend = card(left, "Backend")
        self.backend = choices(backend, "OpenCV (Default)", "Manual (From Scratch)")
        description = label("")
        description.setWordWrap(True)
        backend.addWidget(description)
        backend.addStretch()

        def explain(manual):
            description.setText(
                "Uses the library’s NumPy implementations for geometry, morphology, "
                "components and matching. Processing may take longer."
                if manual else "Uses optimized OpenCV operations for fast detection, "
                "matching and real-time tracking.")
        self.backend.idClicked.connect(explain)
        explain(False)

        right = QVBoxLayout()
        columns.addLayout(right, 1)
        words = card(right, "Search words")
        self.method = choices(words, "Select Words", "Enter Words")
        self.paths = choices(words, "Straight words", "Free path")
        self.file = Picker("Text", [".txt"])
        words.addWidget(self.file)
        self.count = label("", "tag")
        words.addWidget(self.count)
        self.preview = QListWidget()
        words.addWidget(self.preview, 1)
        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText("CAMERA\nPIXEL\nKERNEL")
        words.addWidget(self.editor, 1)
        words.addWidget(label("One English word per line  ·  A–Z only"))
        self.delay = QTimer(self, singleShot=True, interval=180)
        self.delay.timeout.connect(self.refresh)
        self.file.path.textChanged.connect(lambda: self.delay.start())
        self.editor.textChanged.connect(lambda: self.delay.start())
        self.method.idClicked.connect(self.refresh)
        self.refresh()

        footer = QHBoxLayout()
        layout.addLayout(footer)
        self.error = label("", "error")
        self.error.setWordWrap(True)
        footer.addWidget(self.error, 1)
        self.start = button("Start   →", start)
        self.start.setObjectName("primary")
        footer.addWidget(self.start)

    def resizeEvent(self, event):
        narrow = self.width() < 850
        self.columns.setDirection(QBoxLayout.TopToBottom if narrow else QBoxLayout.LeftToRight)
        self.setMinimumHeight(940 if narrow else 510)
        super().resizeEvent(event)

    def describe(self):
        mode = self.mode.checkedId()
        if mode == 2:
            correction = "Horizontal correction on." if self.device.checkedId() == 0 else "Original orientation."
            self.hint.setText(f"{correction} Camera opens on Start.")
        else:
            path = Path(self.inputs.currentWidget().path.text())
            if path.is_file():
                self.hint.setText("Selected   ·   " + path.name)
            else:
                self.hint.setText("PNG, JPG, BMP or TIFF" if not mode else
                                  "MP4, AVI, MOV, MKV, WebM or MPEG")

    def words(self):
        if self.method.checkedId():
            return read_words(text=self.editor.toPlainText())
        return read_words(self.file.path.text())

    def refresh(self):
        direct = bool(self.method.checkedId())
        self.file.setVisible(not direct)
        self.preview.setVisible(not direct)
        self.editor.setVisible(direct)
        self.preview.clear()
        if not direct and not self.file.path.text():
            self.count.setText("PREVIEW")
            self.preview.addItem("Select a UTF-8 .txt file to preview words.")
            return
        try:
            words = self.words()
        except (ValueError, OSError) as exc:
            self.count.setText("CHECK INPUT")
            if not direct:
                self.preview.addItem(str(exc))
            self.count.setToolTip(str(exc))
            return
        self.count.setToolTip("")
        self.count.setText("1 UNIQUE WORD" if len(words) == 1 else f"{len(words)} UNIQUE WORDS")
        if not direct:
            self.preview.addItems([f"  {n:02}     {word}" for n, word in enumerate(words, 1)])

    def session(self):
        mode = self.mode.checkedId()
        if mode == 2:
            device = self.device.checkedId()
            source = self.index.value() if device == 2 else device
        else:
            source = media_path(self.inputs.currentWidget().path.text(), VIDEOS if mode else IMAGES)
        return Session(source, self.words(), ("opencv", "manual")[self.backend.checkedId()],
                       bool(self.paths.checkedId()))
