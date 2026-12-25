from pathlib import Path
import cv2
import string


DATA_DIR = Path("data")
SNAPSHOT_DIR = DATA_DIR / "snapshots"


DIRECTIONS = {
    "r": (0, 1),  "dr": (1, 1),  "d": (1, 0),  "dl": (1, -1),
    "l": (0, -1), "ul": (-1, -1), "u": (-1, 0), "ur": (-1, 1),
}


NORMALIZED_SIZE = 24
FONTS = {
    "Simplex": cv2.FONT_HERSHEY_SIMPLEX,
    "Duplex": cv2.FONT_HERSHEY_DUPLEX,
    "Complex": cv2.FONT_HERSHEY_COMPLEX,
    "Triplex": cv2.FONT_HERSHEY_TRIPLEX
}
ALPHABET = string.ascii_uppercase
SIGMAS = [1, 3, 5]
ASPECT_WEIGHT = 0.14


AR_COLORS = ((74, 111, 245), (241, 168, 62), (111, 199, 75), (50, 176, 246),
             (210, 116, 176), (180, 190, 55), (171, 94, 233), (87, 172, 198),
             (224, 130, 115), (100, 200, 224))
