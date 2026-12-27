"""Resizable analysis pages for the current AR session."""
from html import escape

import cv2
import numpy as np

from PySide6.QtCore import QObject, QPointF, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QHeaderView, QStackedWidget, QTableWidget,
    QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget,
)

from wordsearch import use_backend
from wordsearch.detection.layout import sampling_grid
from wordsearch.detection.perspective import warp_grid
from wordsearch.recognition.segmentation import prepare_cells, get_cells, normalize_letter
from wordsearch.arabic.marks import split_arabic_letter
from wordsearch.preprocessing.thresholding import grid_binary_mask, threshold_cell
from .diagnostics import number
from .widgets import Canvas, choices, label


AR_LABELS = {
    "Source": "المصدر", "Type": "النوع", "File size": "حجم الملف",
    "Resolution": "الأبعاد", "Format": "التنسيق", "Source FPS": "معدل الإطارات",
    "Horizontal flip": "الانعكاس الأفقي", "Duration": "المدة", "Frame": "الإطار",
    "Position (nominal)": "الوقت التقريبي", "Stabilization pass": "تمرير الصورة",
    "State": "الحالة", "Reason": "السبب", "Visible area": "الجزء الظاهر",
    "Sharpness": "الحدّة", "Inliers": "النقاط المتوافقة", "Projection error": "خطأ الإسقاط",
    "Occluded cells": "الخلايا المحجوبة", "Stable frames": "الإطارات المستقرّة",
    "Track age": "عمر التتبّع", "Detections": "مرات الكشف", "Reads": "القراءات",
    "Searches": "مرات البحث", "Votes": "التصويت", "Last read": "آخر قراءة",
    "Accepted frame": "الإطار المعتمد", "Rotation": "الدوران", "Cell width": "عرض الخلية",
    "Frames by state": "الإطارات حسب الحالة", "Read": "القراءة", "Prep": "التحضير",
    "Detect": "الكشف", "Flow": "التدفّق", "Update": "التحديث", "Search": "البحث",
    "Tracker": "التتبّع", "Overlay": "الإسقاط", "Total": "المجموع",
}


def table(rows, arabic=False):
    cells = "".join(
        f"<tr><td>{escape(AR_LABELS.get(key, key) if arabic else key)}</td><td><b>{escape(str(value))}</b></td></tr>"
        for key, value in rows.items())
    return f'<table width="100%" cellpadding="6">{cells}</table>'


def report(browser, html):
    scroll = browser.verticalScrollBar()
    offset = scroll.value()
    browser.setHtml(html)
    scroll.setValue(offset)


class Timeline(QWidget):
    values = ()
    unit = ""

    def paintEvent(self, event):
        if not self.values:
            return
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            peak = max((v for v in self.values if v is not None), default=None)
            if peak is None:
                p.drawText(self.rect(), Qt.AlignCenter, "No measurements yet")
                return
            high = peak or 1
            w, h = self.width() - 12, self.height() - 40
            p.setPen(self.palette().windowText().color())
            p.drawText(6, 16, f"Peak {peak:.2f} {self.unit}")
            p.drawText(6, self.height() - 3, f"Last {len(self.values)} samples")
            p.setPen(QPen(QColor("#489d94"), 2))
            previous = None
            for i, v in enumerate(self.values):
                if v is None:
                    previous = None
                    continue
                point = QPointF(6 + w * i / max(1, len(self.values) - 1), 21 + h * (1 - v / high))
                if previous is not None:
                    p.drawLine(previous, point)
                p.drawPoint(point)
                previous = point


class Grid(QWidget):
    arabic = False

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        self.summary = label("")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.cells = QTableWidget()
        self.cells.setLayoutDirection(Qt.LeftToRight)
        self.cells.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.cells.setSelectionMode(QAbstractItemView.SingleSelection)
        self.cells.currentCellChanged.connect(self.inspect)
        self.cells.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cells.horizontalHeader().setMinimumSectionSize(18)
        self.cells.verticalHeader().setMinimumSectionSize(21)
        self.cells.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.cells)
        self.details = label("")
        self.details.setWordWrap(True)
        self.details.setMinimumHeight(54)
        layout.addWidget(self.details)
        self.matrix = None

    def display(self, reading):
        matrix, confidence, margins, candidates = reading
        if matrix is None:
            self.matrix = None
            self.cells.setRowCount(0)
            self.cells.setColumnCount(0)
            self.summary.setText("بانتظار قراءة الشبكة" if self.arabic else "Waiting for an accepted grid.")
            self.details.clear()
            return
        if matrix is self.matrix:
            return
        self.matrix, self.confidence, self.margins, self.candidates = reading
        self.summary.setText(f"Mean confidence {confidence.mean():.1%}   ·   "
                             f"Unknown {int((matrix == '?').sum())}   ·   Select a cell")
        if self.arabic:
            self.summary.setText(f"متوسط الثقة {confidence.mean():.1%}   ·   "
                                 f"غير مقروء {int((matrix == '?').sum())}   ·   اختر خلية")
        rows, cols = matrix.shape
        self.cells.setRowCount(rows)
        self.cells.setColumnCount(cols)
        for r in range(rows):
            for c in range(cols):
                item = QTableWidgetItem(str(matrix[r, c]))
                item.setTextAlignment(Qt.AlignCenter)
                score = confidence[r, c]
                item.setBackground(QColor.fromHsvF(float(score) * .43, .76, .72, .36))
                item.setToolTip(f"{score:.1%}")
                self.cells.setItem(r, c, item)
        self.cells.setCurrentCell(0, 0)
        self.inspect(0, 0)

    def inspect(self, row, col):
        if self.matrix is None or min(row, col) < 0:
            return
        pos = row, col
        options = "    ".join(f"{v['letter']} {v['score']:.3f}" for v in self.candidates[pos])
        if self.arabic:
            self.details.setText(f"صف {row+1} عمود {col+1}   ·   الثقة {self.confidence[pos]:.1%}"
                                 f"   ·   الفارق {self.margins[pos]:.3f}\nالمرشّحات   {options or '—'}")
            return
        self.details.setText(f"R{row+1} C{col+1}   ·   Confidence {self.confidence[pos]:.1%}"
                             f"   ·   Margin {self.margins[pos]:.3f}\nCandidates   {options or '—'}")


class Signals(QObject):
    ready = Signal(object, object, str)


class Preview(QRunnable):
    def __init__(self, signals, key, backend, data, arabic):
        super().__init__()
        self.arabic = arabic
        self.signals, self.key, self.backend, self.data = signals, key, backend, data

    def run(self):
        data = self.data
        mode = self.key[1]
        try:
            frame = data.frame
            if mode >= 4:
                if data.quad is None:
                    self.signals.ready.emit(self.key, None, "No grid in this frame")
                    return
                with use_backend(self.backend):
                    rows, cols, cell, measured, rotation = data.layout
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    frame = warp_grid(gray, data.quad, cols * cell, rows * cell)[0]
                    if mode >= 5:
                        if self.arabic and data.media.get("Bilateral"):
                            frame = cv2.bilateralFilter(frame, 5, 25, 25)
                        frame = sampling_grid(dict(warped=frame, measured=measured, cell=cell))
                        if mode == 6:
                            if self.arabic:
                                frame = np.rot90(frame, rotation or 0)
                                rotation = 0
                                rows, cols = (length // cell for length in frame.shape)
                                bodies = [split_arabic_letter(tile)[0]
                                          for tile in get_cells(frame, rows, cols, cell)]
                                shapes = np.array([normalize_letter(b, b)[0] for b in bodies])
                                shapes = shapes.reshape(rows, cols, *shapes.shape[1:])
                            else:
                                shapes, _ = prepare_cells(frame, rows, cols, cell)
                            tiles = np.block([list(row) for row in shapes])
                            frame = cv2.normalize(tiles, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                        frame = np.ascontiguousarray(np.rot90(frame, rotation or 0))
            elif mode:
                gray, mask = grid_binary_mask(frame)
                frame = gray if mode == 1 else mask if mode == 2 else threshold_cell(gray)
            fmt = QImage.Format_Grayscale8 if frame.ndim == 2 else QImage.Format_BGR888
            image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0], fmt)
            self.signals.ready.emit(self.key, image.copy(), "")
        except Exception as exc:
            self.signals.ready.emit(self.key, None, str(exc))


class Stages(QWidget):
    """One running preview and one replaceable request, including while paused."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        self.mode = choices(layout, "Input", "Gray", "Mask", "Otsu", "Warp", "OCR", "Cells")
        self.mode.idClicked.connect(self.request)
        self.canvas = Canvas()
        layout.addWidget(self.canvas, 1)
        self.caption = label("")
        layout.addWidget(self.caption)
        self.signals = Signals()
        self.signals.ready.connect(self.done)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.busy = False
        self.reset()

    def reset(self):
        self.data = None
        self.token = object()
        self.canvas.image = None
        self.canvas.reset_zoom()
        self.canvas.update()
        self.caption.clear()

    def request(self):
        if self.busy or self.data is None:
            return
        self.busy = True
        key = self.token, self.mode.checkedId(), self.data.index
        self.pool.start(Preview(self.signals, key, self.backend, self.data, self.arabic))

    def done(self, key, image, message):
        self.busy = False
        if self.data is None:
            return
        token, mode, index = key
        if token is self.token and mode == self.mode.checkedId():
            self.canvas.image = image
            self.canvas.empty_text = message
            self.canvas.update()
            self.caption.setText(f"{self.mode.button(mode).text()}   ·   Sample {index}")
            if index == self.data.index:
                return
        self.request()


class Analysis(QStackedWidget):
    titles = ("Words", "Media", "Stages", "OCR", "Tracking", "Performance")

    def __init__(self, overview):
        super().__init__()
        self.addWidget(overview)
        self.media = QTextBrowser()
        self.stages = Stages()
        self.grid = Grid()
        self.tracking = QTextBrowser()
        performance = QWidget()
        layout = QVBoxLayout(performance)
        self.series = choices(layout, "Time", "Inliers", "Visible", "Error", "Sharpness")
        self.series.idClicked.connect(self.refresh)
        self.chart = Timeline()
        self.chart.setFixedHeight(132)
        layout.addWidget(self.chart)
        self.times = QTextBrowser()
        layout.addWidget(self.times)
        for page in (self.media, self.stages, self.grid, self.tracking, performance):
            self.addWidget(page)
        self.currentChanged.connect(self.refresh)
        self.data = None

    def reset(self, backend, arabic=False):
        self.arabic = self.grid.arabic = self.stages.arabic = arabic
        for i, (en, ar) in enumerate(zip(("Time", "Inliers", "Visible", "Error", "Sharpness"),
                                        ("الزمن", "النقاط", "الظهور", "الخطأ", "الحدّة"))):
            self.series.button(i).setText(ar if arabic else en)
        for i, (en, ar) in enumerate(zip(("Input", "Gray", "Mask", "Otsu", "Warp", "OCR", "Cells"),
                                        ("دخل", "رمادي", "قناع", "أوتسو", "تقويم", "قراءة", "خلايا"))):
            self.stages.mode.button(i).setText(ar if arabic else en)
        self.data = None
        self.stages.reset()
        self.stages.backend = backend
        self.grid.display((None,) * 4)
        self.chart.values = ()
        self.chart.update()
        for browser in (self.media, self.times, self.tracking):
            browser.clear()

    def refresh(self):
        data = self.data
        if data is None:
            return
        page = self.currentWidget()
        if page is self.media:
            report(page, ("<h3>تفاصيل المصدر</h3>" if self.arabic else "<h3>Source details</h3>") + table(data.media, self.arabic))
        elif page is self.grid:
            page.display(data.reading)
        elif page is self.stages:
            page.data = data
            page.request()
        elif page is self.tracking:
            report(page, ("<h3>تتبّع الرقعة</h3>" if self.arabic else "<h3>Grid tracking</h3>") + table(data.tracking, self.arabic))
        elif self.currentIndex() == 5:
            series = self.series.checkedId()
            self.chart.values = [row[series] for row in data.history]
            self.chart.unit = ("ms", "", "%", "px", "")[series]
            self.chart.update()
            rows = "".join(f"<tr><td>{AR_LABELS.get(key, key) if self.arabic else key}</td><td>{number(now)}</td>"
                           f"<td>{avg:.2f}</td><td>{n}</td></tr>"
                           for key, (now, avg, n) in data.timings.items())
            if self.arabic:
                report(self.times, '<h3>أزمنة المعالجة بالميلي ثانية</h3><table width="100%" cellpadding="4">'
                       '<tr><th>المرحلة</th><th>الآن</th><th>المتوسط</th><th>المرات</th></tr>' + rows +
                       '</table><p>يشمل المجموع القراءة والتتبّع والإسقاط. يعتمد متوسط كل مرحلة على الإطارات التي نُفّذت فيها.</p>')
                return
            report(self.times, '<h3>Pipeline time · ms</h3><table width="100%" cellpadding="4">'
                   '<tr><th>Stage</th><th>Now</th><th>Mean</th><th>Runs</th></tr>' + rows +
                   '</table><p>Total includes read, tracker and overlay. Tracker includes its '
                   'substeps. Means use only frames where the stage ran.</p>')
