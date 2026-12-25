from functools import lru_cache
from wordsearch.backend import current_backend, use_backend
import cv2
import numpy as np
from wordsearch.config import ALPHABET
from wordsearch.config import FONTS
from wordsearch.config import SIGMAS
from wordsearch.recognition.segmentation import preprocess_letter


def generate_template(letter, font, sigma, thickness):
    canvas = np.full((96, 96), 255, np.uint8)

    if letter == "I" and font == cv2.FONT_HERSHEY_TRIPLEX:
        cv2.line(canvas, (48, 24), (48, 72), 0, 10, cv2.LINE_AA)
        for y in (24, 72):
            cv2.line(canvas, (34, y), (62, y), 0, 9, cv2.LINE_AA)
    else:
        cv2.putText(canvas, letter, (9, 75), font, 2.6, 0, thickness, cv2.LINE_AA)
    canvas = cv2.GaussianBlur(canvas, (0, 0), sigma)
    return preprocess_letter(canvas)


def build_template_bank():
    template_bank = {letter: [] for letter in ALPHABET}

    for _, letter in enumerate(ALPHABET):

        for font_name, font in FONTS.items():
            thickness = 4 if font_name == "Simplex" else 3

            for sigma in SIGMAS:
                template, ratio = generate_template(letter, font, sigma, thickness)
                template_bank[letter].append({"image": template, "ratio": ratio, "font": font_name, "sigma": sigma})

    return template_bank


def prepare_template_bank(template_bank):
    items = [item for char in ALPHABET for item in template_bank[char]]
    bank = np.array([item["image"].ravel() for item in items], dtype=np.float32)
    ratios = np.array([item["ratio"] for item in items], dtype=np.float32)
    return bank, ratios


@lru_cache(maxsize=2)
def _templates(name):
    with use_backend(name):
        return prepare_template_bank(build_template_bank())


def get_templates():
    """Build templates lazily with the same segmentation as the input cells."""
    return _templates(current_backend())


def __getattr__(name):
    # Keep existing imports of bank and template_ratios usable.
    if name in ("bank", "template_ratios"):
        return get_templates()[int(name == "template_ratios")]
    raise AttributeError(name)
