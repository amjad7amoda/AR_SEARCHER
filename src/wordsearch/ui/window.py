from datetime import datetime

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem, QMessageBox,
    QProgressBar, QScrollArea, QSplitter, QStackedWidget, QStyle, QTabBar, QVBoxLayout, QWidget,
)

from wordsearch.config import AR_COLORS
from .analysis import Analysis
from .session import Worker
from .settings import Settings
from .style import theme
from .widgets import Canvas, Logo, logo_icon, button, card, label


class SettingsStack(QStackedWidget):
    """Let the visible form alone dictate the scroll area's minimum height."""

    def hasHeightForWidth(self):
        return False

    def minimumSizeHint(self):
        return self.currentWidget().minimumSizeHint().expandedTo(self.currentWidget().minimumSize())


class Window(QStackedWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("root")
        self.dark = False
        self.setWindowTitle("AR Searcher")
        self.setWindowIcon(logo_icon())
        self.resize(1120, 750)
        self.setMinimumSize(720, 480)
        self.worker = None
        self.view = None
        self.pending = None
        self.timer = QTimer(self, interval=33)
        self.timer.timeout.connect(self.render)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        setup = QWidget()
        setup.setMinimumWidth(640)
        setup.setObjectName("setup")
        scroll.setWidget(setup)
        setup.setAutoFillBackground(False)
        scroll.viewport().setAutoFillBackground(False)
        self.addWidget(scroll)
        layout = QVBoxLayout(setup)
        layout.setContentsMargins(32, 16, 32, 16)
        layout.setSpacing(16)
        header = QHBoxLayout()
        header.setSpacing(10)
        header.addWidget(Logo())
        header.addWidget(label(" AR Searcher", "brand"))
        header.addStretch()
        self.arabic = False
        self.language = button("العربية", self.switch_language)
        header.addWidget(self.language)
        self.appearance = button("☾   Dark mode", self.toggle_theme)
        header.addWidget(self.appearance)
        layout.addLayout(header)
        self.forms = SettingsStack()
        self.forms.addWidget(Settings(self.start))
        self.forms.addWidget(Settings(self.start, arabic=True))
        layout.addWidget(self.forms)
        self.build_viewer()
        self.update_theme()

    @property
    def settings(self):
        return self.forms.currentWidget()

    def text_for(self, english, arabic):
        return arabic if self.arabic else english

    def switch_language(self):
        if self.currentIndex() == 1:
            self.finish("switch")
            return
        self.arabic = not self.arabic
        self.forms.setCurrentIndex(int(self.arabic))
        self.setLayoutDirection(Qt.RightToLeft if self.arabic else Qt.LeftToRight)
        self.language.setText(self.text_for("العربية", "English"))
        self.switch_view.setText(self.language.text())
        self.settings.error.clear()
        self.settings.refresh()
        self.update_theme()

    def toggle_theme(self):
        self.dark = not self.dark
        self.update_theme()

    def update_theme(self):
        self.appearance.setText(self.text_for("☼   Light mode", "☼   فاتح") if self.dark
                                else self.text_for("☾   Dark mode", "☾   داكن"))
        self.view_theme.setText(self.appearance.text())
        self.setStyleSheet(theme(self.dark))
        self.update()

    def build_viewer(self):
        page = QWidget()
        self.addWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)
        top = QHBoxLayout()
        layout.addLayout(top)
        top.setSpacing(10)
        top.addWidget(Logo())
        top.addWidget(label(" AR Searcher", "brand"))
        top.addStretch()
        self.source = label("", "tag")
        self.source.setMinimumWidth(0)
        top.addWidget(self.source)
        top.addSpacing(12)
        self.view_theme = button("", self.toggle_theme)
        top.addWidget(self.view_theme)
        self.switch_view = button("العربية", self.switch_language)
        top.addWidget(self.switch_view)
        self.back = button("←  Settings", lambda: self.finish("back"))
        top.addWidget(self.back)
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
        gallery = QWidget()
        gallery_layout = QVBoxLayout(gallery)
        gallery_layout.setContentsMargins(0, 0, 0, 0)
        self.gallery_title = label("Images")
        gallery_layout.addWidget(self.gallery_title)
        self.gallery = QListWidget()
        self.gallery.setIconSize(QSize(104, 76))
        self.gallery.currentRowChanged.connect(self.select_folder_image)
        gallery_layout.addWidget(self.gallery)
        gallery.setMinimumWidth(140)
        gallery.setMaximumWidth(185)
        self.gallery_panel = gallery
        self.split.addWidget(gallery)
        gallery.hide()
        self.canvas = Canvas()
        self.canvas.setMinimumWidth(140)
        self.split.addWidget(self.canvas)
        panel = QWidget()
        side = QVBoxLayout(panel)
        side.setContentsMargins(0, 0, 0, 0)
        info = card(side, "Tracking")
        self.tracking_title = info.itemAt(0).widget()
        self.state = label("", "tag")
        self.metrics = label("")
        self.metrics.setWordWrap(True)
        info.addWidget(self.state)
        info.addWidget(self.metrics)
        results = card(side, "Words")
        self.word_title = results.itemAt(0).widget()
        self.total = label("")
        word_tools = QHBoxLayout()
        word_tools.addWidget(self.total, 1)
        self.all_paths = button("All paths", lambda: self.words.setCurrentRow(-1))
        word_tools.addWidget(self.all_paths)
        results.addLayout(word_tools)
        self.progress = QProgressBar()
        self.progress.setFixedHeight(6)
        self.progress.setTextVisible(False)
        results.addWidget(self.progress)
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
        self.split.setSizes([150, 646, 402])
        self.split.setStretchFactor(1, 1)
        self.tabs.currentChanged.connect(self.analysis.setCurrentIndex)
        self.tabs.tabBarClicked.connect(self.open_tab)
        self.tabs.tabBarDoubleClicked.connect(lambda: self.resize_analysis("expand"))
        controls = QHBoxLayout()
        controls.setSpacing(6)
        layout.addLayout(controls)
        self.message = label("")
        self.message.setWordWrap(True)
        controls.addWidget(self.message, 1)
        self.mirror = button("Mirror")
        self.correct = button("Correct")
        for control in (self.mirror, self.correct):
            control.setCheckable(True)
            controls.addWidget(control)
            control.toggled.connect(self.sync_orientation)
        self.mirror.toggled.connect(self.update_image)
        self.pause = button("Pause", self.toggle)
        self.reset = button("Reset", lambda: self.finish("reset"))
        self.stop = button("Stop", lambda: self.finish("stop"))
        self.save = button("Save snapshot", self.snapshot)
        self.save.setObjectName("primary")
        self.path_index = 0
        self.next = button("Next path (N)", self.next_path)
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
        self.expand.setText(self.text_for("Restore", "استعادة") if self.canvas.isHidden() else self.text_for("Expand", "تكبير"))
        self.hide_panel.setText(self.text_for("Show", "إظهار") if self.analysis.isHidden() else self.text_for("Hide", "إخفاء"))
        self.analysis.refresh()

    def sync_orientation(self):
        if self.worker:
            for control, flag in ((self.correct, self.worker.correct), (self.mirror, self.worker.mirror)):
                if control.isChecked():
                    flag.set()
                else:
                    flag.clear()

    def next_path(self):
        self.path_index += 1
        self.inspect_word(self.words.currentRow())

    def update_image(self):
        if self.view is not None:
            self.canvas.image = self.view.selected_image(self.words.currentRow(), self.mirror.isChecked(), self.path_index)
            self.canvas.update()

    def inspect_word(self, index):
        self.update_image()
        if index < 0 or self.view is None:
            self.paths.setText(self.text_for("Select a word to inspect its path.", "اختر كلمة لمعاينة مسارها."))
            self.paths.setToolTip("")
            return
        word = self.session.words[index]
        result = self.view.diagnostics.results.get(word, {})
        paths = []
        matches = result.get("matches", [])
        prefix = ""
        if self.session.free and matches:
            current = self.path_index % len(matches)
            prefix = self.text_for("Path", "المسار") + f" {current + 1}/{len(matches)}"
            matches = [matches[current]]
        for hit in matches:
            cells = " → ".join(f"R{r+1} C{c+1}" for r, c in hit["cells"])
            paths.append(f"{prefix or hit.get('direction', '')}   {cells}")
        text = "\n".join(paths) or result.get("status", "Pending").replace("_", " ").title()
        if not paths and self.arabic:
            text = {"not_found": "غير موجودة", "ambiguous": "عدّة احتمالات"}.get(result.get("status"), "انتظار")
        self.paths.setText(text if len(text) <= 85 else text[:80] + "…")
        self.paths.setToolTip(text)

    def start(self):
        self.settings.delay.stop()
        self.settings.refresh()
        try:
            self.session = self.settings.session()
        except (ValueError, OSError) as exc:
            self.settings.summary.clear()
            self.settings.error.setText(str(exc))
            return
        self.mirror.setChecked(False)
        self.correct.setChecked(False)
        self.setCurrentIndex(1)
        self.launch()

    def launch(self):
        self.view = None
        self.folder_views = []
        self.gallery.clear()
        folder = self.settings.mode.checkedId() == 3
        self.gallery_panel.setVisible(folder)
        self.gallery_title.setText(self.text_for("Images", "الصور"))
        self.analysis.reset(self.session.backend, self.arabic)
        for i, name in enumerate(("الكلمات", "المصدر", "المراحل", "الحروف", "التتبّع", "الأداء")):
            self.tabs.setTabText(i, self.text_for(Analysis.titles[i], name))
        self.tracking_title.setText(self.text_for("Tracking", "التتبّع"))
        self.word_title.setText(self.text_for("Words", "الكلمات"))
        self.back.setText(self.text_for("←  Settings", "الإعدادات  →"))
        self.all_paths.setText(self.text_for("All paths", "كل المسارات"))
        self.save.setText(self.text_for("Save snapshot", "حفظ صورة"))
        if self.settings.mode.checkedId() == 2:
            self.save.setText(self.text_for("Save", "حفظ"))
        self.reset.setText(self.text_for("Reset", "إعادة"))
        self.stop.setText(self.text_for("Stop", "إيقاف"))
        self.canvas.empty_text = self.text_for("Reading source…", "جارٍ فتح المصدر…")
        self.resize_analysis("restore")
        self.canvas.reset_zoom()
        self.canvas.setToolTip(self.text_for("Scroll to zoom · Drag to pan · Double-click to fit",
                                             "عجلة الفأرة للتكبير، اسحب للتحريك وانقر مرتين لإعادة الحجم"))
        self.canvas.image = None
        self.canvas.update()
        self.state.setText(self.text_for("INITIALIZING", "جارٍ التحضير"))
        self.metrics.clear()
        self.message.setText(self.text_for("Opening source…", "جارٍ فتح المصدر…"))
        mode = self.settings.mode.checkedId()
        name = ("IMAGE", "VIDEO", f"CAMERA {self.session.source}", "IMAGE FOLDER")[mode]
        if self.arabic:
            name = ("صورة", "فيديو", f"كاميرا {self.session.source}", "مجلّد صور")[mode]
        self.source.setText(f"{name}    /    {self.session.backend.upper()}")
        self.show_words((None,) * len(self.session.words))
        self.inspect_word(-1)
        self.mirror.setText(self.text_for("Mirror (M)", "عكس العرض (M)"))
        self.correct.setText(self.text_for("Correct (U)", "تصحيح (U)"))
        self.mirror.setToolTip(self.text_for("Mirror display only", "عكس العرض فقط"))
        self.correct.setToolTip(self.text_for("Flip camera input before reading", "عكس صورة الكاميرا قبل القراءة"))
        for control, key in ((self.mirror, "M"), (self.correct, "U")):
            control.setVisible(mode == 2)
            control.setEnabled(mode == 2)
            control.setShortcut(key)
        self.pause.setVisible(mode in (1, 2))
        self.path_index = 0
        self.next.setText(self.text_for("Next path (N)", "المسار التالي (N)"))
        self.next.setShortcut("N")
        self.next.setVisible(self.session.free)
        self.pause.setText(self.text_for("Pause", "إيقاف مؤقت"))
        self.pause.setEnabled(True)
        self.stop.setEnabled(True)
        self.reset.setEnabled(True)
        self.save.setEnabled(False)
        self.worker = Worker(self.session)
        self.sync_orientation()
        self.worker.image_ready.connect(self.add_folder_image)
        self.worker.finished.connect(self.finished)
        self.worker.start()
        self.timer.start()

    def show_words(self, statuses):
        self.words.clear()
        found = statuses.count("exact")
        uncertain = statuses.count("uncertain") + statuses.count("ambiguous")
        missing = statuses.count("not_found")
        self.progress.setRange(0, len(statuses))
        self.progress.setValue(found)
        self.total.setWordWrap(True)
        self.total.setText(self.text_for(f"{found}/{len(statuses)} found · {missing} missing · {uncertain} uncertain",
                                          f"{found}/{len(statuses)} مطابقة · {missing} غائبة · {uncertain} غير مؤكدة"))
        for i, (word, status) in enumerate(zip(self.session.words, statuses)):
            tag = {None: "Pending", "exact": "Found", "not_found": "Missing"}.get(status, "Uncertain")
            if self.arabic:
                tag = {None: "انتظار", "exact": "مطابقة", "not_found": "غير موجودة",
                       "ambiguous": "عدّة احتمالات", "uncertain": "غير مؤكدة"}[status]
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

    def add_folder_image(self, view):
        item = QListWidgetItem()
        if view is not None:
            image = view.image.scaled(self.gallery.iconSize(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            item.setIcon(QIcon(QPixmap.fromImage(image)))
            number = len(self.folder_views) + 1
            item.setData(Qt.AccessibleTextRole, self.text_for(f"Image {number}", f"الصورة {number}"))
        else:
            item.setIcon(self.gallery.style().standardIcon(QStyle.SP_MessageBoxWarning))
            item.setData(Qt.AccessibleTextRole, self.text_for("Unreadable image", "صورة غير قابلة للقراءة"))
        self.folder_views.append(view)
        self.gallery.addItem(item)
        if self.gallery.currentRow() < 0:
            self.gallery.setCurrentRow(0)

    def select_folder_image(self, index):
        if index < 0:
            return
        self.path_index = 0
        self.words.setCurrentRow(-1)
        self.view = None
        self.canvas.reset_zoom()
        view = self.folder_views[index]
        if view is not None:
            self.show_view(view)
            self.inspect_word(-1)
            return
        self.analysis.reset(self.session.backend, self.arabic)
        self.show_words((None,) * len(self.session.words))
        self.inspect_word(-1)
        self.state.setText(self.text_for("Unreadable", "تعذّرت القراءة"))
        self.metrics.clear()
        self.canvas.image = None
        self.canvas.empty_text = self.text_for("Cannot read this image", "تعذّرت قراءة هذه الصورة")
        self.canvas.update()
        self.save.setEnabled(False)
        self.message.setText(self.canvas.empty_text)

    def render(self):
        if self.worker is None:
            return
        if self.worker.paused.is_set() and not self.worker.isFinished():
            return
        view = self.worker.latest
        if view is None or view is self.view:
            return
        self.show_view(view)

    def show_view(self, view):
        changed = not self.view or view.diagnostics.reading[0] is not self.view.diagnostics.reading[0]
        self.view = view
        self.analysis.data = view.diagnostics
        if self.analysis.isVisible():
            self.analysis.refresh()
        if changed:
            selected = self.words.currentRow()
            self.show_words(view.statuses)
            self.words.setCurrentRow(selected)
        self.update_image()
        self.save.setEnabled(True)
        self.state.setText({"SEARCH": "بحث", "LOCK": "تثبيت", "READ": "قراءة",
                            "TRACK": "تتبّع", "LOST": "فقدان الرقعة"}.get(view.state, view.state)
                           if self.arabic else view.state)
        self.metrics.setText(f"Grid   {view.grid}     ·     {view.fps:.1f} FPS\n"
                             f"Frame   {view.image.width()} × {view.image.height()}")
        if self.arabic:
            self.metrics.setText(f"الرقعة   {view.grid}   ·   {view.fps:.1f} إطار/ث\n"
                                 f"الصورة   {view.image.width()} × {view.image.height()}")
        if not self.pending and (self.worker is None or not self.worker.paused.is_set()):
            status = (self.text_for("Image processed", "تمت قراءة الصورة") if self.folder_views
                      else self.text_for("Processing", "جارٍ المعالجة"))
            self.message.setText(view.reason or status)

    def toggle(self):
        paused = self.worker.paused
        if paused.is_set():
            paused.clear()
            self.pause.setText(self.text_for("Pause", "إيقاف مؤقت"))
            self.message.setText(self.text_for("Processing", "جارٍ المعالجة"))
        else:
            paused.set()
            self.pause.setText(self.text_for("Resume", "متابعة"))
            self.message.setText(self.text_for("Paused", "متوقف مؤقتاً"))

    def finish(self, action):
        if self.pending == "close":
            return
        self.pending = action
        if self.worker:
            self.worker.stop.set()
            self.message.setText(self.text_for("Stopping…", "جارٍ الإيقاف…"))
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
        self.correct.setEnabled(False)
        self.pause.setEnabled(False)
        self.stop.setEnabled(False)
        self.reset.setEnabled(True)
        if error and not self.pending:
            self.settings.summary.clear()
            self.settings.error.setText(error)
            self.pending = "back"
        self.transition()

    def transition(self):
        action, self.pending = self.pending, None
        if action == "close":
            self.close()
        elif action in ("back", "switch"):
            self.gallery.clear()
            self.folder_views.clear()
            self.analysis.stages.reset()
            self.setCurrentIndex(0)
            if action == "switch":
                self.switch_language()
        elif action == "reset":
            self.launch()
        elif action == "stop":
            self.message.setText(self.text_for("Stopped", "توقّف"))
        elif self.view:
            self.message.setText(self.view.reason or (self.text_for("Video ended", "انتهى الفيديو")
                              if self.settings.mode.checkedId() == 1 else self.text_for("Image processed", "تمت قراءة الصورة")))

    def closeEvent(self, event):
        if self.worker:
            event.ignore()
            self.finish("close")
        else:
            event.accept()

    def snapshot(self):
        image = self.canvas.image
        name = datetime.now().strftime("AR_%Y%m%d_%H%M%S.png")
        dialog = QFileDialog(self, self.text_for("Save snapshot", "حفظ صورة"))
        dialog.setAcceptMode(QFileDialog.AcceptSave)
        dialog.setNameFilter("PNG (*.png)")
        dialog.setDefaultSuffix("png")
        dialog.selectFile(name)
        if dialog.exec():
            if not image.save(dialog.selectedFiles()[0], "PNG"):
                QMessageBox.warning(self, self.text_for("Save failed", "تعذّر الحفظ"),
                                    self.text_for("Choose a writable location.", "اختر مجلّداً قابلاً للكتابة."))
