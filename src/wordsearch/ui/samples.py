"""Locate examples in a checkout, installed wheel or standalone bundle."""
from pathlib import Path
import sys


def samples(arabic):
    if getattr(sys, "frozen", False):
        root = Path(sys._MEIPASS) / "data"
    else:
        root = Path(__file__).resolve().parents[3] / "data"
        if not (root / "words/example.txt").is_file():
            root = Path(sys.prefix) / "share/ar-searcher"
    choices = (
        [("الحيوانات", "ar_grids/1.png", "arabic_animals.txt"),
         ("المفردات", "ar_grids/2.png", "arabic_vocabulary.txt")]
        if arabic else
        [("Sample image", "en_grids/example_1.png", "example.txt"),
         ("Sample video", "videos/test_video.mp4", "example.txt")]
    )
    for name, media, words in choices:
        source, file = root / media, root / "words" / words
        if source.is_file() and file.is_file():
            yield name, str(source), str(file)
