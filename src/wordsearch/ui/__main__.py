import os
import sys

from PySide6.QtWidgets import QApplication

from .window import Window


def main():
    # OpenCV wheels may export their private Qt 5 paths during package import.
    for key in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if "/cv2/qt/" in os.getenv(key, ""):
            os.environ.pop(key)
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
