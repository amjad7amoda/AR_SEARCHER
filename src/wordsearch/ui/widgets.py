from PySide6.QtCore import Qt, QRect
from PySide6.QtGui import QPainter, QPen, QColor, QFont
from PySide6.QtWidgets import (
    QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QVBoxLayout, QWidget,
)


def label(text, role="muted"):
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(role)
    return widget


def button(text, action=None):
    widget = QPushButton(text)
    widget.setCursor(Qt.PointingHandCursor)
    if action:
        widget.clicked.connect(action)
    return widget


def card(parent, title):
    box = QFrame()
    box.setObjectName("card")
    parent.addWidget(box)
    layout = QVBoxLayout(box)
    layout.setContentsMargins(22, 20, 22, 20)
    layout.setSpacing(14)
    layout.addWidget(label(title, "heading"))
    return layout


def choices(parent, *items):
    group = QButtonGroup(parent)
    strip = QFrame()
    strip.setObjectName("segments")
    parent.addWidget(strip)
    row = QHBoxLayout(strip)
    row.setContentsMargins(2, 2, 2, 2)
    row.setSpacing(0)
    for i, text in enumerate(items):
        option = button(text)
        option.setCheckable(True)
        group.addButton(option, i)
        row.addWidget(option, 1)
    group.button(0).setChecked(True)
    return group


class Picker(QWidget):
    def __init__(self, kind, extensions):
        super().__init__()
        self.kind = kind
        self.pattern = " ".join("*" + ext for ext in extensions)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.path = QLineEdit()
        self.path.setPlaceholderText(f"Choose {kind.lower()} file…")
        self.path.textChanged.connect(self.path.setToolTip)
        row.addWidget(self.path)
        self.browse_button = button("Browse", self.browse)
        row.addWidget(self.browse_button)

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(
            self, f"Select {self.kind}", "", f"{self.kind} ({self.pattern});;All files (*)")
        if path:
            self.path.setText(path)


class Logo(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(40, 40)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(self.palette().windowText().color(), 3, Qt.SolidLine, Qt.RoundCap))
        p.translate(20, 20)
        for _ in range(4):
            p.drawLine(-16, -9, -16, -16)
            p.drawLine(-16, -16, -9, -16)
            p.rotate(90)
        p.setFont(QFont("Sans Serif", 15, QFont.Bold))
        p.drawText(QRect(-16, -16, 32, 32), Qt.AlignCenter, "A")


class Canvas(QWidget):
    image = None

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(220, 240, 255, 75)))
        p.setBrush(QColor(23, 31, 37, 165))
        p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 22, 22)
        if self.image is None:
            p.setPen(QColor("#adbed2"))
            p.drawText(self.rect(), Qt.AlignCenter, getattr(self, "empty_text", "Reading source…"))
            return
        size = self.image.size().scaled(self.rect().adjusted(12, 12, -12, -12).size(), Qt.KeepAspectRatio)
        target = QRect(0, 0, size.width(), size.height())
        target.moveCenter(self.rect().center())
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(target, self.image)
