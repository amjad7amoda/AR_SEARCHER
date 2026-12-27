from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QSize
from PySide6.QtGui import QIcon, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QBoxLayout, QFileDialog, QHBoxLayout, QListWidget, QPlainTextEdit, QComboBox, QStackedWidget,
    QVBoxLayout, QWidget, QSizePolicy,
)

from .cameras import list_cameras
from .session import IMAGES, VIDEOS, Session, media_path, read_words
from .samples import samples
from .widgets import Picker, button, card, choices, label


class Settings(QWidget):
    def __init__(self, start, arabic=False):
        super().__init__()
        self.arabic = arabic
        self.setLayoutDirection(Qt.RightToLeft if arabic else Qt.LeftToRight)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        self.setAcceptDrops(True)
        title = QHBoxLayout()
        intro = QVBoxLayout()
        intro.setSpacing(3)
        intro.addWidget(label("بحث جديد" if arabic else "New search", "title"))
        intro.addWidget(label("اختر رقعة الكلمات أو جرّب أحد الأمثلة." if arabic else
                              "Choose a puzzle or start with a sample."))
        title.addLayout(intro)
        title.addStretch()
        self.examples = []
        for name, image, words in samples(arabic):
            example = button("▷  " + name)
            example.setObjectName("example")
            example.clicked.connect(lambda checked=False, i=image, w=words: self.example(i, w))
            self.examples.append(example)
            title.addWidget(example)
        layout.addLayout(title)
        self.columns = columns = QHBoxLayout()
        columns.setSpacing(18)
        layout.addLayout(columns, 1)
        left = QVBoxLayout()
        columns.addLayout(left, 1)
        left.setSpacing(16)
        source = card(left, "المصدر" if arabic else "Puzzle source", "01")
        modes = ("صورة", "فيديو", "كاميرا", "مجلّد صور") if arabic else ("Image", "Video", "Camera", "Folder")
        self.mode = choices(source, *modes)
        self.drop = button("", self.browse_source)
        self.drop.setObjectName("drop")
        self.drop.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.drop.setMinimumHeight(70)
        self.drop.setIconSize(QSize(80, 48))
        source.addWidget(self.drop, 1)
        self.inputs = QStackedWidget()
        source.addWidget(self.inputs)
        self.image = Picker("Image", IMAGES)
        self.video = Picker("Video", VIDEOS)
        self.inputs.addWidget(self.image)
        self.inputs.addWidget(self.video)
        camera = QWidget()
        row = QHBoxLayout(camera)
        row.setContentsMargins(0, 0, 0, 0)
        self.device = QComboBox()
        self.device.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.device.setMinimumContentsLength(10)
        row.addWidget(self.device, 1)
        self.scan_button = button("تحديث" if arabic else "Refresh", self.refresh_cameras)
        row.addWidget(self.scan_button)
        self.inputs.addWidget(camera)
        folder = QWidget()
        folder_row = QHBoxLayout(folder)
        folder_row.setContentsMargins(0, 0, 0, 0)
        self.folder = None
        self.folder_label = label("")
        self.folder_label.setWordWrap(True)
        folder_row.addWidget(self.folder_label, 1)
        folder_row.addWidget(button("تصفّح" if arabic else "Browse", self.browse_folder))
        self.extension = QComboBox()
        self.extension.addItem("كل الامتدادات" if arabic else "All extensions", None)
        for extension in IMAGES:
            self.extension.addItem(extension, extension)
        folder_row.addWidget(self.extension)
        self.inputs.addWidget(folder)
        self.inputs.setFixedHeight(42)
        self.hint = label("")
        self.hint.setWordWrap(True)
        self.hint.setMaximumHeight(44)
        source.addWidget(self.hint)
        left.setStretch(0, 1)
        source.addStretch()
        self.mode.idClicked.connect(lambda mode: source.setStretch(source.count() - 1, int(mode == 2)))
        self.mode.idClicked.connect(self.inputs.setCurrentIndex)
        self.mode.idClicked.connect(self.describe)
        self.mode.idClicked.connect(self.refresh_cameras)
        for picker in (self.image, self.video):
            picker.path.textChanged.connect(self.describe)
        self.describe()

        backend = card(left, "طريقة الحل" if arabic else "Search options", "02")
        self.paths = choices(backend, "خط مستقيم" if arabic else "Straight lines", "مسار حر" if arabic else "Free path")
        self.backend = choices(backend, "OpenCV", "يدوي" if arabic else "Manual · NumPy")
        description = label("")
        description.setWordWrap(True)
        backend.addWidget(description)

        def explain():
            manual = self.backend.checkedId()
            free = self.paths.checkedId()
            if arabic:
                path = "يمكن للمسار الانعطاف بين الخلايا المتجاورة." if free else "البحث في ثمانية اتجاهات مستقيمة."
                engine = "معالجة يدوية أبطأ." if manual else "معالجة سريعة."
            else:
                path = "Turn between adjacent cells." if free else "Search in eight directions."
                engine = "Slower manual processing." if manual else "Fast processing."
            description.setText(f"{path}  {engine}")
        self.backend.idClicked.connect(explain)
        self.paths.idClicked.connect(explain)
        explain()

        right = QVBoxLayout()
        columns.addLayout(right, 1)
        words = card(right, "كلمات البحث" if arabic else "Search words", "03")
        self.method = choices(words, "ملف كلمات" if arabic else "Word file", "كتابة الكلمات" if arabic else "Type words")
        self.method.button(1).setChecked(True)
        self.file = Picker("Text", [".txt"])
        words.addWidget(self.file)
        self.count = label("", "tag")
        words.addWidget(self.count)
        self.preview = QListWidget()
        self.preview.setAcceptDrops(False)
        words.addWidget(self.preview, 1)
        self.editor = QPlainTextEdit()
        self.editor.setAcceptDrops(False)
        self.editor.setPlaceholderText("حصان\nغزال\nثعلب" if arabic else "CAMERA\nPIXEL\nKERNEL")
        words.addWidget(self.editor, 1)
        words.addWidget(label("كلمة في كل سطر  ·  ٢٨ حرفاً دون تشكيل" if arabic else "One English word per line  ·  A–Z only"))
        self.delay = QTimer(self, singleShot=True, interval=180)
        self.delay.timeout.connect(self.refresh)
        self.file.path.textChanged.connect(lambda: self.delay.start())
        self.editor.textChanged.connect(lambda: self.delay.start())
        self.method.idClicked.connect(self.refresh)

        footer = QHBoxLayout()
        layout.addLayout(footer)
        self.error = label("", "error")
        self.error.setWordWrap(True)
        footer.setSpacing(0)
        footer.addWidget(self.error)
        self.summary = label("")
        footer.addWidget(self.summary)
        footer.addStretch()
        self.start = button("ابدأ البحث   ←" if arabic else "Solve puzzle   →", start)
        self.start.setObjectName("primary")
        self.start.setShortcut("Ctrl+Return")
        self.start.setToolTip("Ctrl + Enter")
        footer.addWidget(self.start)
        self.refresh()
        self.mode.idClicked.connect(self.refresh)
        for picker in (self.image, self.video):
            picker.path.textChanged.connect(self.refresh)
        self.device.currentIndexChanged.connect(self.refresh)

        if arabic:
            for picker, title in zip((self.image, self.video, self.file), ("صورة", "فيديو", "ملف كلمات")):
                picker.path.setPlaceholderText("اختر " + title)
                picker.browse_button.setText("تصفّح")
                picker.dialog_title = "اختر " + title
            option = self.editor.document().defaultTextOption()
            option.setTextDirection(Qt.RightToLeft)
            option.setAlignment(Qt.AlignRight | Qt.AlignAbsolute)
            self.editor.document().setDefaultTextOption(option)

    def example(self, media, words):
        self.mode.button(int(Path(media).suffix.lower() in VIDEOS)).click()
        self.inputs.currentWidget().path.setText(media)
        self.method.button(0).click()
        self.file.path.setText(words)
        self.refresh()
        self.start.click()

    def resizeEvent(self, event):
        narrow = self.width() < 900
        self.columns.setDirection(QBoxLayout.TopToBottom if narrow else QBoxLayout.LeftToRight)
        self.setMinimumHeight(940 if narrow else 0)
        if self.parentWidget():
            self.parentWidget().updateGeometry()
        super().resizeEvent(event)

    def refresh_cameras(self):
        if self.mode.checkedId() != 2:
            return
        previous = self.device.currentData()
        self.device.clear()
        for index, name in list_cameras():
            self.device.addItem(f"{name}  ·  {index}", index)
        available = bool(self.device.count())
        self.device.setEnabled(available)
        if available:
            self.device.setCurrentIndex(max(0, self.device.findData(previous)))
        else:
            self.device.addItem("لا توجد كاميرات" if self.arabic else "No cameras found")
        self.error.clear()
        self.describe()

    def browse_folder(self):
        path = QFileDialog.getExistingDirectory(self, "اختر مجلّد صور" if self.arabic else "Select image folder",
                                                str(self.folder or ""))
        if path:
            self.set_folder(Path(path))

    def set_folder(self, path):
        self.folder = path
        self.folder_label.setText(path.name[:22] or str(path))
        self.folder_label.setToolTip(str(path))
        self.refresh()

    def browse_source(self):
        if self.mode.checkedId() == 3:
            self.browse_folder()
        elif self.mode.checkedId() in (0, 1):
            self.inputs.currentWidget().browse()

    def dragEnterEvent(self, event):
        if any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            ext = path.suffix.lower()
            if path.is_dir():
                self.mode.button(3).click()
                self.set_folder(path)
            elif ext in IMAGES or ext in VIDEOS:
                self.mode.button(int(ext in VIDEOS)).click()
                self.inputs.currentWidget().path.setText(str(path))
            elif ext == ".txt":
                self.method.button(0).click()
                self.file.path.setText(str(path))
            else:
                self.error.setText("صيغة غير مدعومة" if self.arabic else "Unsupported file type")
                return
        event.acceptProposedAction()
        self.refresh()

    def describe(self):
        mode = self.mode.checkedId()
        self.drop.setVisible(mode != 2)
        self.drop.setIcon(QIcon())
        self.drop.setText("＋   اسحب الملف هنا أو اضغط للاختيار" if self.arabic else "＋   Drop a file here or click to browse")
        if mode == 2:
            if self.device.currentData() is None:
                self.hint.setText("وصّل كاميرا واضغط تحديث" if self.arabic else "Connect a camera and click Refresh.")
            else:
                self.hint.setText("تفتح الكاميرا عند البدء. M لعكس العرض و U لتصحيح القراءة."
                                  if self.arabic else "Camera opens on Start. M mirrors the view. U corrects mirrored input.")
        elif mode == 3:
            self.drop.setText("＋   اسحب مجلّد صور هنا" if self.arabic else "＋   Drop an image folder here")
            self.hint.setText("اختر مجلّداً وامتداد الصور المراد قراءتها."
                              if self.arabic else "Choose a folder and the image extension to load.")
        else:
            path = Path(self.inputs.currentWidget().path.text())
            if path.is_file():
                self.drop.setText("تغيير الملف" if self.arabic else "Change file")
                self.hint.setText(path.name[:48])
                if mode == 0:
                    reader = QImageReader(str(path))
                    reader.setAutoTransform(True)
                    if reader.size().isValid():
                        reader.setScaledSize(reader.size().scaled(self.drop.iconSize(), Qt.KeepAspectRatio))
                        self.drop.setIcon(QIcon(QPixmap.fromImage(reader.read())))
            else:
                self.hint.setText("PNG, JPG, BMP or TIFF" if not mode else
                                  "MP4, AVI, MOV, MKV, WebM or MPEG")

    def words(self):
        if self.method.checkedId():
            return read_words(text=self.editor.toPlainText(), arabic=self.arabic)
        return read_words(self.file.path.text(), arabic=self.arabic)

    def refresh(self):
        direct = bool(self.method.checkedId())
        self.file.setVisible(not direct)
        self.preview.setVisible(not direct)
        self.editor.setVisible(direct)
        self.preview.clear()
        self.error.clear()
        self.summary.clear()
        mode = self.mode.checkedId()
        ready = (self.device.currentData() is not None if mode == 2 else
                 self.folder is not None if mode == 3 else
                 Path(self.inputs.currentWidget().path.text()).is_file())
        if not ready:
            self.summary.setText("اختر المصدر للبدء" if self.arabic else "Choose a source to get started")
        elif not (self.editor.toPlainText().strip() if direct else self.file.path.text()):
            self.summary.setText("أضف كلمات البحث" if self.arabic else "Add your search words")
        if not direct and not self.file.path.text():
            self.count.setText("معاينة" if self.arabic else "Preview")
            self.preview.addItem("اسحب ملف كلمات بترميز UTF-8 هنا" if self.arabic else "Drop a UTF-8 text file here.")
            return
        if direct and not self.editor.toPlainText().strip():
            self.count.setText("عدد الكلمات   0" if self.arabic else "0 words")
            return
        try:
            words = self.words()
        except (ValueError, OSError) as exc:
            self.count.setText("تحقّق من الكلمات" if self.arabic else "Check your words")
            self.error.setText(str(exc))
            self.summary.clear()
            return
        if ready:
            self.summary.setText("جاهز للبحث   ·   Ctrl + Enter" if self.arabic else "Ready to solve   ·   Ctrl + Enter")
        self.count.setText("1 unique word" if len(words) == 1 else f"{len(words)} unique words")
        if self.arabic:
            self.count.setText(f"عدد الكلمات المختلفة  ·  {len(words)}")
        if not direct:
            self.preview.addItems([f"  {n:02}     {word}" for n, word in enumerate(words, 1)])

    def session(self):
        mode = self.mode.checkedId()
        if mode == 2:
            source = self.device.currentData()
            if source is None:
                raise ValueError(self.hint.text())
        elif mode == 3:
            if self.folder is None or not self.folder.is_dir():
                raise ValueError("اختر مجلّد صور موجوداً." if self.arabic else "Choose an existing image folder.")
            source = self.folder
        else:
            source = media_path(self.inputs.currentWidget().path.text(), VIDEOS if mode else IMAGES, self.arabic)
        return Session(source, self.words(), ("opencv", "manual")[self.backend.checkedId()], arabic=self.arabic, free=self.paths.checkedId() == 1,
                       extension=self.extension.currentData() if mode == 3 else None)
