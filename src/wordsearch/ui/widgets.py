from PySide6.QtCore import Qt, QRect, QPoint, QSize
from PySide6.QtGui import QPainter, QPen, QColor, QPixmap, QIcon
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


def card(parent, title, step=None):
    box = QFrame()
    box.setObjectName("card")
    parent.addWidget(box)
    layout = QVBoxLayout(box)
    layout.setContentsMargins(18, 14, 18, 14)
    layout.setSpacing(10)
    if step:
        heading = QHBoxLayout()
        heading.addWidget(label(step, "step"))
        heading.addWidget(label(title, "heading"), 1)
        layout.addLayout(heading)
    else:
        layout.addWidget(label(title, "heading"))
    return layout


def choices(parent, *items):
    group = QButtonGroup(parent)
    strip = QFrame()
    strip.setObjectName("segments")
    parent.addWidget(strip)
    row = QHBoxLayout(strip)
    row.setContentsMargins(4, 4, 4, 4)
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
        self.dialog_title = f"Select {kind}"
        self.pattern = " ".join("*" + ext for ext in extensions)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.path = QLineEdit()
        self.path.setClearButtonEnabled(True)
        self.path.setAcceptDrops(False)
        self.path.setLayoutDirection(Qt.LeftToRight)
        self.path.setPlaceholderText(f"Choose {kind.lower()} file…")
        self.path.textChanged.connect(self.path.setToolTip)
        row.addWidget(self.path)
        self.browse_button = button("Browse", self.browse)
        row.addWidget(self.browse_button)

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(
            self, self.dialog_title, "", f"{self.kind} ({self.pattern});;All files (*)")
        if path:
            self.path.setText(path)


def logo_icon():
    pixmap = QPixmap(96, 96)
    pixmap.fill(Qt.transparent)
    with QPainter(pixmap) as p:
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#5746d9"))
        p.drawRoundedRect(0, 0, 96, 96, 25, 25)
        p.setPen(QPen(QColor("#73f2d1"), 17, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(23, 73, 73, 23)
        p.setPen(QPen(Qt.white, 10, Qt.SolidLine, Qt.RoundCap))
        for x in (23, 48, 73):
            for y in (23, 48, 73):
                if x + y != 96:
                    p.drawPoint(x, y)
    return QIcon(pixmap)


class Logo(QLabel):
    def __init__(self):
        super().__init__()
        self.setPixmap(logo_icon().pixmap(QSize(40, 40)))


class Canvas(QWidget):
    image = None

    def __init__(self):
        super().__init__()
        self.reset_zoom()

    def reset_zoom(self):
        self.zoom = 1.0
        self.offset = QPoint()
        self.drag_origin = None
        self.unsetCursor()
        self.update()

    def wheelEvent(self, event):
        if self.image is None or not event.angleDelta().y():
            event.ignore()
            return
        zoom = min(6, max(1, self.zoom * 1.2 ** (event.angleDelta().y() / 120)))
        if zoom == 1:
            self.reset_zoom()
            return
        anchor = event.position().toPoint() - self.rect().center()
        self.offset = anchor + (self.offset - anchor) * (zoom / self.zoom)
        self.zoom = zoom
        self.setCursor(Qt.OpenHandCursor)
        self.update()

    def mousePressEvent(self, event):
        if self.zoom > 1 and event.button() == Qt.LeftButton:
            self.drag_origin = event.position().toPoint() - self.offset
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.drag_origin is not None:
            self.offset = event.position().toPoint() - self.drag_origin
            self.update()

    def mouseReleaseEvent(self, event):
        if self.drag_origin is not None:
            self.drag_origin = None
            self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, event):
        self.reset_zoom()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(220, 240, 255, 75)))
        p.setBrush(QColor("#10182a"))
        p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 15, 15)
        if self.image is None:
            p.setPen(QColor("#adbed2"))
            p.drawText(self.rect(), Qt.AlignCenter, getattr(self, "empty_text", "Reading source…"))
            return
        size = self.image.size().scaled(self.rect().adjusted(12, 12, -12, -12).size(), Qt.KeepAspectRatio)
        size *= self.zoom
        dx = max(0, (size.width() - self.width()) // 2 + 12)
        dy = max(0, (size.height() - self.height()) // 2 + 12)
        self.offset = QPoint(max(-dx, min(dx, self.offset.x())), max(-dy, min(dy, self.offset.y())))
        target = QRect(QPoint(), size)
        target.moveCenter(self.rect().center() + self.offset)
        p.setClipRect(self.rect().adjusted(10, 10, -10, -10))
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(target, self.image)
