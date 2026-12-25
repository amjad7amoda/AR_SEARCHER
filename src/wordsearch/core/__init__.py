"""Manual NumPy implementations for comparison with OpenCV."""

from .geometry import (
    normalize_points,
    compute_homography_dlt,
    transform_points,
    compute_homography_ransac,
    compute_homography,
    inverse_warp_bilinear,
)
from .matching import ncc
from .morphology import (
    active_neighbors,
    erosion,
    dilation,
    opening,
    closing,
)
from .components import (
    connected_components,
    ordered_labels,
)

__all__ = [
    "normalize_points",
    "compute_homography_dlt",
    "transform_points",
    "compute_homography_ransac",
    "compute_homography",
    "inverse_warp_bilinear",
    "ncc",
    "active_neighbors",
    "erosion",
    "dilation",
    "opening",
    "closing",
    "connected_components",
    "ordered_labels",
]
