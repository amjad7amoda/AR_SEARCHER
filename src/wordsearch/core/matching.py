import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def ncc(image, template):
    """Compute uncentered normalized cross-correlation over valid grayscale windows."""
    image = np.asarray(image, dtype=np.float64)
    template = np.asarray(template, dtype=np.float64)
    if image.ndim != 2 or template.ndim != 2:
        raise ValueError("Expected two grayscale images.")

    h, w = template.shape
    if not h or not w or h > image.shape[0] or w > image.shape[1]:
        raise ValueError("The template must be nonempty and fit inside the image.")

    # Reuse the template energy at every position.
    windows = sliding_window_view(image, (h, w))
    scores = np.zeros(windows.shape[:2])
    template_energy = np.sum(template ** 2)

    # Compare a row of windows and skip zero denominators.
    for r, row in enumerate(windows):
        products = np.sum(row * template, axis=(1, 2))
        energy = np.sum(row ** 2, axis=(1, 2))
        denominator = np.sqrt(energy * template_energy)
        valid = denominator > 0
        scores[r, valid] = products[valid] / denominator[valid]

    return scores
