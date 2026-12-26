from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QBoxLayout, QFileDialog, QHBoxLayout, QListWidget, QPlainTextEdit, QComboBox, QSpinBox, QStackedWidget,
    QVBoxLayout, QWidget,
)

from .cameras import list_cameras
from .session import IMAGES, VIDEOS, Session, media_path, read_words
from .widgets import Picker, button, card, choices, label


class Settings(QWidget):
    def __init__(self, start, arabic=False):
        super().__init__()
        self.arabic = arabic
        self.setLayoutDirection(Qt.RightToLeft if arabic else Qt.LeftToRight)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(18)
        title = QHBoxLayout()
        title.addWidget(label("بحث جديد" if arabic else "New search", "title"))
        title.addStretch()
        self.examples = []
        samples = (
            [("الحيوانات", "data/ar_grids/1.png", "data/words/arabic_animals.txt"),
             ("المفردات", "data/ar_grids/2.png", "data/words/arabic_vocabulary.txt")]
            if arabic else
            [("Example image", "data/en_grids/example_1.png", "data/words/example_words.txt"),
             ("Example video", "data/videos/test_video.mp4", "data/words/example_words.txt")]
        )
        for name, image, words in samples:
            if Path(image).is_file() and Path(words).is_file():
                example = button(name)
                example.clicked.connect(lambda checked=False, i=image, w=words: self.example(i, w))
                self.examples.append(example)
                title.addWidget(example)
        layout.addLayout(title)
        self.columns = columns = QHBoxLayout()
        columns.setSpacing(18)
        layout.addLayout(columns, 1)
        left = QVBoxLayout()
        columns.addLayout(left, 1)
        source = card(left, "المصدر" if arabic else "Source")
        modes = ("صورة", "فيديو", "كاميرا", "مجلّد صور") if arabic else ("Image", "Video", "Live camera", "Image folder")
        self.mode = choices(source, *modes)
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
        self.inputs.setFixedHeight(48)
        self.hint = label("")
        self.hint.setWordWrap(True)
        source.addWidget(self.hint)
        frame_limit = QHBoxLayout()
        limit_label = label("الحد الأقصى للإطارات" if arabic else "Max Frames")
        self.max_frames = QSpinBox()
        self.max_frames.setRange(0, 2_147_483_647)
        self.max_frames.setSpecialValueText("بلا حد" if arabic else "Unlimited")
        limit_label.setBuddy(self.max_frames)
        self.max_frames.setAccessibleName(limit_label.text())
        frame_limit.addWidget(limit_label)
        frame_limit.addWidget(self.max_frames, 1)
        source.addLayout(frame_limit)
        source.addStretch()
        self.mode.idClicked.connect(self.inputs.setCurrentIndex)
        self.mode.idClicked.connect(self.describe)
        self.mode.idClicked.connect(self.refresh_cameras)
        for picker in (self.image, self.video):
            picker.path.textChanged.connect(self.describe)
        self.describe()

        backend = card(left, "المعالجة" if arabic else "Backend")
        self.backend = choices(backend, "OpenCV", "يدوي" if arabic else "Manual (From Scratch)")
        description = label("")
        description.setWordWrap(True)
        backend.addWidget(description)
        backend.addStretch()

        def explain(manual):
            if arabic:
                description.setText("تنفيذ يدوي للهندسة والمورفولوجيا والمكوّنات المتصلة باستخدام NumPy. قد تستغرق القراءة وقتاً أطول."
                                    if manual else "كشف الرقعة وقراءة الحروف وتتبّعها باستخدام OpenCV وNumPy.")
                return
            description.setText(
                "Uses the library’s NumPy implementations for geometry, morphology, "
                "components and matching. Processing may take longer."
                if manual else "Uses optimized OpenCV operations for fast detection, "
                "matching and real-time tracking.")
        self.backend.idClicked.connect(explain)
        explain(False)

        right = QVBoxLayout()
        columns.addLayout(right, 1)
        words = card(right, "كلمات البحث" if arabic else "Search words")
        self.paths = choices(words, "خط مستقيم" if arabic else "Straight words", "مسار حر" if arabic else "Free path")
        self.method = choices(words, "ملف كلمات" if arabic else "Select Words", "كتابة الكلمات" if arabic else "Enter Words")
        self.file = Picker("Text", [".txt"])
        words.addWidget(self.file)
        self.count = label("", "tag")
        words.addWidget(self.count)
        self.preview = QListWidget()
        words.addWidget(self.preview, 1)
        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText("حصان\nغزال\nثعلب" if arabic else "CAMERA\nPIXEL\nKERNEL")
        words.addWidget(self.editor, 1)
        words.addWidget(label("كلمة في كل سطر  ·  ٢٨ حرفاً دون تشكيل" if arabic else "One English word per line  ·  A–Z only"))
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
        self.start = button("ابدأ   ←" if arabic else "Start   →", start)
        self.start.setObjectName("primary")
        footer.addWidget(self.start)

        if arabic:
            for picker, title in zip((self.image, self.video, self.file), ("صورة", "فيديو", "ملف كلمات")):
                picker.path.setPlaceholderText("اختر " + title)
                picker.browse_button.setText("تصفّح")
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
        narrow = self.width() < 850
        self.columns.setDirection(QBoxLayout.TopToBottom if narrow else QBoxLayout.LeftToRight)
        self.setMinimumHeight(940 if narrow else 510)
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
            self.folder = Path(path)
            self.folder_label.setText(self.folder.name)
            self.folder_label.setToolTip(path)

    def describe(self):
        mode = self.mode.checkedId()
        if mode == 2:
            if self.device.currentData() is None:
                self.hint.setText("وصّل كاميرا واضغط تحديث" if self.arabic else "Connect a camera and click Refresh.")
            else:
                self.hint.setText("تفتح الكاميرا عند البدء. M لعكس العرض و U لتصحيح القراءة."
                                  if self.arabic else "Camera opens on Start. M mirrors the view. U corrects mirrored input.")
        elif mode == 3:
            self.hint.setText("اختر مجلّداً وامتداد الصور المراد قراءتها."
                              if self.arabic else "Choose a folder and the image extension to load.")
        else:
            path = Path(self.inputs.currentWidget().path.text())
            if path.is_file():
                self.hint.setText(("المصدر   ·   " if self.arabic else "Selected   ·   ") + path.name)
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
        if not direct and not self.file.path.text():
            self.count.setText("معاينة" if self.arabic else "PREVIEW")
            self.preview.addItem("اختر ملف كلمات بترميز UTF-8" if self.arabic else "Select a UTF-8 .txt file to preview words.")
            return
        try:
            words = self.words()
        except (ValueError, OSError) as exc:
            self.count.setText("تحقّق من الكلمات" if self.arabic else "CHECK INPUT")
            if not direct:
                self.preview.addItem(str(exc))
            self.count.setToolTip(str(exc))
            return
        self.count.setToolTip("")
        self.count.setText("1 UNIQUE WORD" if len(words) == 1 else f"{len(words)} UNIQUE WORDS")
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
            source = media_path(self.inputs.currentWidget().path.text(), VIDEOS if mode else IMAGES)
        return Session(source, self.words(), ("opencv", "manual")[self.backend.checkedId()], arabic=self.arabic, free=self.paths.checkedId() == 1,
                       extension=self.extension.currentData() if mode == 3 else None,
                       max_frames=self.max_frames.value() or None)
