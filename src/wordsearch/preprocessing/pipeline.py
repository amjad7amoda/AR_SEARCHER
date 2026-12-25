import cv2


def downscale_frame(frame, scale=0.5):
    if not 0 < scale <= 1:
        raise ValueError("Scale must be greater than 0 and at most 1.")

    height, width = frame.shape[:2]
    new_size = (int(width * scale), int(height * scale))

    return cv2.resize(
        frame,
        new_size,
        interpolation=cv2.INTER_AREA
    )

def prepare_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return gray, downscale_frame(gray, min(1.0, 640 / max(gray.shape)))
