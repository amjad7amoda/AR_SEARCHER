from datetime import datetime

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem, QMessageBox,
    QScrollArea, QSplitter, QStackedWidget, QTabBar, QVBoxLayout, QWidget,
)

from wordsearch.config import AR_COLORS
from .analysis import Analysis
from .session import Worker
from .settings import Settings
from .style import glass_style, paint_background
from .widgets import Canvas, Logo, button, card, label


class Window(QStackedWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("root")
        self.dark = True
        self.setStyleSheet(glass_style(self.dark))
        self.setWindowTitle("AR Searcher")
        self.resize(1100, 730)
        self.setMinimumSize(720, 480)
        self.worker = None
        self.pending = None
        self.timer = QTimer(self, interval=33)
        self.timer.timeout.connect(self.render)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        setup = QWidget()
        setup.setMinimumSize(640, 600)
        setup.setObjectName("setup")
        scroll.setWidget(setup)
        setup.setAutoFillBackground(False)
        scroll.viewport().setAutoFillBackground(False)
        self.addWidget(scroll)
        layout = QVBoxLayout(setup)
        layout.setContentsMargins(36, 26, 36, 28)
        layout.setSpacing(28)
        header = QHBoxLayout()
        header.addWidget(Logo())
        header.addWidget(label(" AR Searcher", "brand"))
        header.addStretch()
        self.appearance = button("☼   Light mode", self.toggle_theme)
        header.addWidget(self.appearance)
        layout.addLayout(header)
        self.settings = Settings(self.start)
        layout.addWidget(self.settings)
        self.build_viewer()

    def toggle_theme(self):
        self.dark = not self.dark
        self.appearance.setText("☼   Light mode" if self.dark else "☾   Dark mode")
        self.setStyleSheet(glass_style(self.dark))
        self.update()

    def paintEvent(self, event):
        paint_background(self)

    def build_viewer(self):
        page = QWidget()
        self.addWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)
        top = QHBoxLayout()
        layout.addLayout(top)
        top.addWidget(Logo())
        top.addWidget(label(" AR Searcher", "brand"))
        top.addStretch()
        self.source = label("", "tag")
        top.addWidget(self.source)
        top.addSpacing(12)
        top.addWidget(button("←  Settings", lambda: self.finish("back")))
        toolbar = QHBoxLayout()
        layout.addLayout(toolbar)
        self.tabs = QTabBar()
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        for name in Analysis.titles:
            self.tabs.addTab(name)
        toolbar.addWidget(self.tabs, 1)
        self.expand = button("Expand", lambda: self.resize_analysis("expand"))
        self.hide_panel = button("Hide", lambda: self.resize_analysis("hide"))
        toolbar.addWidget(self.expand)
        toolbar.addWidget(self.hide_panel)

        self.split = QSplitter(Qt.Horizontal)
        self.split.setHandleWidth(12)
        self.split.setChildrenCollapsible(False)
        layout.addWidget(self.split, 1)
        self.canvas = Canvas()
        self.canvas.setMinimumWidth(140)
        self.split.addWidget(self.canvas)
        panel = QWidget()
        side = QVBoxLayout(panel)
        side.setContentsMargins(0, 0, 0, 0)
        info = card(side, "Tracking")
        self.state = label("", "tag")
        self.metrics = label("")
        self.metrics.setWordWrap(True)
        info.addWidget(self.state)
        info.addWidget(self.metrics)
        results = card(side, "Words")
        self.total = label("")
        results.addWidget(self.total)
        self.words = QListWidget()
        results.addWidget(self.words, 1)
        self.paths = label("Select a word to inspect its path.")
        self.paths.setWordWrap(True)
        self.paths.setMaximumHeight(55)
        results.addWidget(self.paths)
        self.words.currentRowChanged.connect(self.inspect_word)
        side.setStretch(1, 1)
        self.analysis = Analysis(panel)
        self.analysis.setMinimumWidth(350)
        self.split.addWidget(self.analysis)
        self.split.setSizes([646, 402])
        self.split.setStretchFactor(0, 1)
        self.tabs.currentChanged.connect(self.analysis.setCurrentIndex)
        self.tabs.tabBarClicked.connect(self.open_tab)
        self.tabs.tabBarDoubleClicked.connect(lambda: self.resize_analysis("expand"))
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.message = label("")
        self.message.setWordWrap(True)
        controls.addWidget(self.message, 1)
        self.pause = button("Pause", self.toggle)
        self.reset = button("Reset", lambda: self.finish("reset"))
        self.stop = button("Stop", lambda: self.finish("stop"))
        self.save = button("Save snapshot", self.snapshot)
        self.save.setObjectName("primary")
        self.next = button("Next path (N)", lambda: self.worker and self.worker.next_path.set())
        self.next.setShortcut("N")
        for control in (self.next, self.pause, self.reset, self.stop, self.save):
            controls.addWidget(control)

    def open_tab(self, index):
        if index >= 0 and self.analysis.isHidden():
            self.resize_analysis("restore")

    def resize_analysis(self, mode):
        if mode == "expand" and self.canvas.isVisible():
            self.analysis.show()
            self.canvas.hide()
        elif mode == "hide" and self.analysis.isVisible():
            self.canvas.show()
            self.analysis.hide()
        else:
            self.canvas.show()
            self.analysis.show()
        self.expand.setText("Restore" if self.canvas.isHidden() else "Expand")
        self.hide_panel.setText("Show" if self.analysis.isHidden() else "Hide")
        self.analysis.refresh()

    def inspect_word(self, index):
        if index < 0 or self.view is None:
            self.paths.setText("Select a word to inspect its path.")
            return
        word = self.session.words[index]
        result = self.view.diagnostics.results.get(word, {})
        paths = []
        for hit in result.get("matches", []):
            cells = " → ".join(f"R{r+1} C{c+1}" for r, c in hit["cells"])
            paths.append(f"{hit.get('direction', 'free')}   {cells}")
        text = "\n".join(paths) or result.get("status", "Pending").replace("_", " ").title()
        self.paths.setText(text if len(text) <= 85 else text[:80] + "…")
        self.paths.setToolTip(text)

    def start(self):
        self.settings.error.clear()
        try:
            self.session = self.settings.session()
        except (ValueError, OSError) as exc:
            self.settings.error.setText(str(exc))
            return
        self.setCurrentIndex(1)
        self.launch()

    def launch(self):
        self.view = None
        self.analysis.reset(self.session.backend)
        self.resize_analysis("restore")
        self.canvas.image = None
        self.canvas.update()
        self.state.setText("INITIALIZING")
        self.metrics.clear()
        self.message.setText("Opening source…")
        mode = self.settings.mode.checkedId()
        name = ("IMAGE", "VIDEO", f"CAMERA {self.session.source}")[mode]
        self.source.setText(f"{name}    /    {self.session.backend.upper()}")
        self.show_words((None,) * len(self.session.words))
        self.pause.setVisible(mode != 0)
        self.next.setVisible(self.session.free)
        self.pause.setText("Pause")
        self.pause.setEnabled(True)
        self.stop.setEnabled(True)
        self.reset.setEnabled(True)
        self.save.setEnabled(False)
        self.worker = Worker(self.session)
        self.worker.finished.connect(self.finished)
        self.worker.start()
        self.timer.start()

    def show_words(self, statuses):
        self.words.clear()
        found = statuses.count("exact")
        uncertain = statuses.count("uncertain") + statuses.count("ambiguous")
        missing = statuses.count("not_found")
        self.total.setWordWrap(True)
        self.total.setText(f"{found} found · {missing} missing · {uncertain} uncertain")
        for i, (word, status) in enumerate(zip(self.session.words, statuses)):
            tag = {None: "Pending", "exact": "Found", "not_found": "Missing"}.get(status, "Uncertain")
            item = QListWidgetItem(f"{word}    ·    {tag}")
            if status in ("exact", "uncertain"):
                dot = QPixmap(14, 14)
                dot.fill(Qt.transparent)
                with QPainter(dot) as painter:
                    painter.setRenderHint(QPainter.Antialiasing)
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QColor(*AR_COLORS[i % len(AR_COLORS)][::-1]))
                    painter.drawEllipse(1, 1, 12, 12)
                item.setIcon(QIcon(dot))
            item.setToolTip(item.text())
            self.words.addItem(item)

    def render(self):
        if self.worker.paused.is_set() and not self.worker.isFinished():
            return
        view = self.worker.latest
        if view is None or view is self.view:
            return
        changed = not self.view or view.diagnostics.reading[0] is not self.view.diagnostics.reading[0]
        self.view = view
        self.analysis.data = view.diagnostics
        if self.analysis.isVisible():
            self.analysis.refresh()
        if changed:
            selected = self.words.currentRow()
            self.show_words(view.statuses)
            self.words.setCurrentRow(selected)
        self.canvas.image = view.image
        self.canvas.update()
        self.save.setEnabled(True)
        self.state.setText(view.state)
        self.metrics.setText(f"Grid   {view.grid}     ·     {view.fps:.1f} FPS\n"
                             f"Frame   {view.image.width()} × {view.image.height()}")
        if not self.worker.paused.is_set() and not self.pending:
            self.message.setText(view.reason or "Processing")

    def toggle(self):
        paused = self.worker.paused
        if paused.is_set():
            paused.clear()
            self.pause.setText("Pause")
            self.message.setText("Processing")
        else:
            paused.set()
            self.pause.setText("Resume")
            self.message.setText("Paused")

    def finish(self, action):
        if self.pending == "close":
            return
        self.pending = action
        if self.worker:
            self.worker.stop.set()
            self.message.setText("Stopping…")
            for control in (self.reset, self.stop, self.pause):
                control.setEnabled(False)
        else:
            self.transition()

    def finished(self):
        self.timer.stop()
        self.render()
        error = self.worker.error
        self.worker.deleteLater()
        self.worker = None
        self.pause.setEnabled(False)
        self.stop.setEnabled(False)
        self.reset.setEnabled(True)
        if error and not self.pending:
            self.settings.error.setText(error)
            self.pending = "back"
        self.transition()

    def transition(self):
        action, self.pending = self.pending, None
        if action == "close":
            self.close()
        elif action == "back":
            self.analysis.stages.reset()
            self.setCurrentIndex(0)
        elif action == "reset":
            self.launch()
        elif action == "stop":
            self.message.setText("Stopped")
        elif self.view:
            self.message.setText(self.view.reason or ("Video ended" if self.settings.mode.checkedId()
                                                      else "Image processed"))

    def closeEvent(self, event):
        if self.worker:
            event.ignore()
            self.finish("close")
        else:
            event.accept()

    def snapshot(self):
        image = self.canvas.image
        name = datetime.now().strftime("AR_%Y%m%d_%H%M%S.png")
        dialog = QFileDialog(self, "Save snapshot")
        dialog.setAcceptMode(QFileDialog.AcceptSave)
        dialog.setNameFilter("PNG (*.png)")
        dialog.setDefaultSuffix("png")
        dialog.selectFile(name)
        if dialog.exec():
            if not image.save(dialog.selectedFiles()[0], "PNG"):
                QMessageBox.warning(self, "Save failed", "Choose a writable location.")
