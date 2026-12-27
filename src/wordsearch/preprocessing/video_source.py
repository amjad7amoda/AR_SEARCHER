from pathlib import Path
import cv2
import numpy as np


class VideoSource:

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(self, source=0, width=1280, height=720, *, extension=None):
        self.source = source
        self.cap = None
        self.image_paths = []
        self.image_index = 0

        if isinstance(source, int):
            self.source_type = "camera"

        elif isinstance(source, (str, Path)):
            source_path = Path(source)

            if not source_path.exists():
                raise FileNotFoundError(f"Source does not exist: {source_path}")

            if source_path.is_dir():
                self.source_type = "image_folder"
                extensions = self.IMAGE_EXTENSIONS
                if extension:
                    suffix = "." + extension.lower().lstrip("*.")
                    if suffix not in extensions:
                        raise ValueError(f"Unsupported image extension: {extension}")
                    extensions = {suffix}
                self.image_paths = sorted(
                    path for path in source_path.iterdir()
                    if path.is_file()
                    and path.suffix.lower() in extensions
                )

                if not self.image_paths:
                    raise ValueError(f"No supported images found in: {source_path}")

            elif source_path.suffix.lower() in self.IMAGE_EXTENSIONS:
                self.source_type = "image"
                self.image_paths = [source_path]

            elif source_path.is_file():
                self.source_type = "video"

            else:
                raise ValueError(f"Unsupported source: {source_path}")

        else:
            raise TypeError("Source must be a camera index, file path, or folder path.")

        if self.source_type in ("camera", "video"):
            capture_source = source if self.source_type == "camera" else str(source_path)
            self.cap = cv2.VideoCapture(capture_source)

            if not self.cap.isOpened():
                self.cap.release()
                raise RuntimeError(f"Could not open source: {source}")

            if self.source_type == "camera":
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):

        if self.source_type in ("camera", "video"):
            return self.cap.read()

        if self.image_index >= len(self.image_paths):
            return False, None

        image_path = self.image_paths[self.image_index]
        self.image_index += 1
        # Let Python open Unicode paths, including Arabic filenames on Windows.
        try:
            data = np.fromfile(image_path, dtype=np.uint8)
        except OSError:
            return False, None
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None

        if frame is None:
            return False, None

        return True, frame

    def release(self):

        if self.cap is not None:
            self.cap.release()
