import cv2


def threshold_cell(cell_img, method="otsu", block_size=31, C=10):

    if method == "global":

        _, binary = cv2.threshold(
            cell_img,
            127,
            255,
            cv2.THRESH_BINARY_INV
        )

    elif method == "otsu":

        _, binary = cv2.threshold(
            cell_img,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

    elif method == "adaptive":

        binary = cv2.adaptiveThreshold(
            cell_img,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            C
        )

    else:
        raise ValueError("Unknown threshold method")

    return binary


def grid_binary_mask(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    block = max(15, int(min(h, w) // 25) | 1)
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block, 3
    )

    return gray, binary


def letter_binary_mask(gray):
    h, w = gray.shape
    block = max(15, int(min(h, w) // 25) | 1)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block, 10
    )
