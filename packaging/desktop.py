"""Entry point for the portable application and its post-build check."""
import sys

from wordsearch.ui.__main__ import main


def smoke_test():
    from PySide6.QtWidgets import QApplication
    from wordsearch.ui.window import Window
    from wordsearch.ui.samples import samples
    from wordsearch.preprocessing.video_source import VideoSource
    from wordsearch.ui.session import Worker

    app = QApplication([])
    window = Window()
    window.show()
    app.processEvents()
    for arabic in (False, True):
        if arabic:
            window.switch_language()
        if len(window.settings.examples) != 2:
            return 2
        _, image, words = next(samples(arabic))
        form = window.settings
        form.image.path.setText(image)
        form.method.button(0).click()
        form.file.path.setText(words)
        worker = Worker(form.session())
        worker.run()
        if worker.error or not worker.latest or "exact" not in worker.latest.statuses:
            return 3
    video = VideoSource(list(samples(False))[1][1])
    try:
        if not video.read()[0]:
            return 4
    finally:
        video.release()
    window.close()
    return 0


if __name__ == "__main__":
    sys.exit(smoke_test() if "--self-test" in sys.argv else main())
