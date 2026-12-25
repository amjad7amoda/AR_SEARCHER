import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def active_neighbors(image, kernel, use_min):
    """Gather active kernel samples per pixel with neutral padding for min or max."""
    image = np.asarray(image)
    kernel = np.asarray(kernel, dtype=bool)
    if image.ndim != 2 or kernel.ndim != 2 or not kernel.any():
        raise ValueError("Expected a 2D image and a nonempty 2D kernel.")

    # Ignore pixels outside the image during min or max.
    if image.dtype == bool:
        border = use_min
    elif np.issubdtype(image.dtype, np.integer):
        limits = np.iinfo(image.dtype)
        border = limits.max if use_min else limits.min
    else:
        border = np.inf if use_min else -np.inf

    # Place the anchor at the center of the kernel.
    h, w = kernel.shape
    top, left = h // 2, w // 2
    padding = ((top, h - top - 1), (left, w - left - 1))
    padded = np.pad(image, padding, mode="constant", constant_values=border)
    windows = sliding_window_view(padded, kernel.shape)
    return windows[..., kernel]


def erosion(image, kernel):
    """Take the minimum under the active kernel elements."""
    return active_neighbors(image, kernel, use_min=True).min(axis=-1)


def dilation(image, kernel):
    """Take the maximum under the active kernel elements."""
    return active_neighbors(image, kernel, use_min=False).max(axis=-1)


def opening(image, kernel):
    """Erode then dilate with the same kernel."""
    return dilation(erosion(image, kernel), kernel)


def closing(image, kernel):
    """Dilate then erode with the same kernel."""
    return erosion(dilation(image, kernel), kernel)
