import numpy as np


def normalize_points(points):
    """Center 2D points and scale their mean distance to sqrt(2). Return points and transform."""
    points = np.asarray(points, dtype=np.float64)
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    mean_distance = np.mean(np.linalg.norm(centered, axis=1))

    if mean_distance < 1e-10:
        raise ValueError("Points are too close to a single location.")

    scale = np.sqrt(2) / mean_distance

    T = np.array([
        [scale, 0, -scale * centroid[0]],
        [0, scale, -scale * centroid[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    points_h = np.column_stack((points, np.ones(len(points))))
    normalized_h = (T @ points_h.T).T
    normalized_points = normalized_h[:, :2]

    return normalized_points, T


def compute_homography_dlt(src_points, dst_points):
    """Estimate a source-to-destination homography from at least four point pairs."""
    src_points = np.asarray(src_points, dtype=np.float64)
    dst_points = np.asarray(dst_points, dtype=np.float64)

    if src_points.shape != dst_points.shape:
        raise ValueError("Source and destination points must have the same shape.")

    if src_points.ndim != 2 or src_points.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2).")

    if len(src_points) < 4:
        raise ValueError("At least 4 point correspondences are required.")

    src_norm, T_src = normalize_points(src_points)
    dst_norm, T_dst = normalize_points(dst_points)

    A = []
    for (x, y), (u, v) in zip(src_norm, dst_norm):
        A.append([
            -x, -y, -1,
             0,  0,  0,
             u*x, u*y, u
        ])

        A.append([
             0,  0,  0,
            -x, -y, -1,
             v*x, v*y, v
        ])

    A = np.asarray(A, dtype=np.float64)
    # Four pairs need the ninth right singular vector. For tall systems
    # reduced SVD retains all nine while avoiding a large square left matrix.
    _, _, Vt = np.linalg.svd(A, full_matrices=len(A) < 9)
    H_norm = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_norm @ T_src

    if abs(H[2, 2]) > 1e-10:
        H /= H[2, 2]
    else:
        H /= np.linalg.norm(H)

    return H


def transform_points(points, H):
    """Project an (N, 2) point array through a homography."""
    points = np.asarray(points, dtype=np.float64)
    points_h = np.column_stack((points, np.ones(len(points))))
    transformed_h = (H @ points_h.T).T
    return transformed_h[:, :2] / transformed_h[:, 2:3]


def compute_homography_ransac(src_points, dst_points, iterations=100, threshold=3.0, seed=None):
    """Return the refitted homography and the winning sample’s Boolean inlier mask."""
    src_points = np.asarray(src_points, dtype=np.float64)
    dst_points = np.asarray(dst_points, dtype=np.float64)

    if src_points.shape != dst_points.shape:
        raise ValueError("Source and destination points must have the same shape.")

    if src_points.ndim != 2 or src_points.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2).")

    if len(src_points) < 4:
        raise ValueError("At least 4 correspondences are required.")

    rng = np.random.default_rng(seed)

    best_H = None
    best_inliers = None
    best_count = 0

    for _ in range(iterations):

        sample_indices = rng.choice(len(src_points), 4, replace=False)
        sample_src = src_points[sample_indices]
        sample_dst = dst_points[sample_indices]

        try:
            H_candidate = compute_homography_dlt(sample_src, sample_dst)
            predicted_dst = transform_points(src_points, H_candidate)
            errors = np.linalg.norm(predicted_dst - dst_points, axis=1)

            inliers = errors < threshold
            inlier_count = np.sum(inliers)

            if inlier_count > best_count:
                best_count = inlier_count
                best_H = H_candidate
                best_inliers = inliers

        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue

    if best_H is None or best_count < 4:
        raise ValueError("RANSAC failed to find a valid Homography.")

    final_H = compute_homography_dlt(
        src_points[best_inliers],
        dst_points[best_inliers]
    )

    return final_H, best_inliers


def compute_homography(src_points, dst_points, use_ransac=False, iterations=100, threshold=3.0, seed=None):
    """Return the DLT homography, optionally rejecting outliers with RANSAC."""
    if use_ransac:
        H, inliers = compute_homography_ransac(
            src_points,
            dst_points,
            iterations=iterations,
            threshold=threshold,
            seed=seed
        )

        return H

    else:
        H = compute_homography_dlt(src_points, dst_points)

        return H


def inverse_warp_bilinear(image, H, out_width, out_height, *, pipeline_mode=False):
    """Inverse bilinear warp. Pipeline mode uses zero padding and nearest rounding."""
    image = np.asarray(image)
    H = np.asarray(H, dtype=np.float64)
    src_height, src_width = image.shape[:2]
    H_inv = np.linalg.inv(H)

    x_dst, y_dst = np.meshgrid(
        np.arange(out_width),
        np.arange(out_height)
    )

    points_dst = np.stack([
        x_dst.ravel(),
        y_dst.ravel(),
        np.ones(out_width * out_height)
    ])

    points_src = H_inv @ points_dst

    x_src = points_src[0] / points_src[2]
    y_src = points_src[1] / points_src[2]

    if pipeline_mode:
        # Allow partial samples on the zero border, including the last row/column.
        image = np.pad(image, [(1, 1), (1, 1)] + [(0, 0)] * (image.ndim - 2))
        src_height, src_width = image.shape[:2]
        x_src = x_src + 1
        y_src = y_src + 1

    valid = (
        np.isfinite(x_src) &
        np.isfinite(y_src) &
        (x_src >= 0) &
        (x_src < src_width - 1) &
        (y_src >= 0) &
        (y_src < src_height - 1)
    )

    x0 = np.floor(x_src[valid]).astype(int)
    y0 = np.floor(y_src[valid]).astype(int)

    x1 = x0 + 1
    y1 = y0 + 1

    dx = x_src[valid] - x0
    dy = y_src[valid] - y0

    w00 = (1 - dx) * (1 - dy)
    w10 = dx * (1 - dy)
    w01 = (1 - dx) * dy
    w11 = dx * dy

    Q00 = image[y0, x0].astype(np.float64)
    Q10 = image[y0, x1].astype(np.float64)
    Q01 = image[y1, x0].astype(np.float64)
    Q11 = image[y1, x1].astype(np.float64)

    if image.ndim == 2:
        # Grayscale image
        interpolated = (
            Q00 * w00 +
            Q10 * w10 +
            Q01 * w01 +
            Q11 * w11
        )
    else:
        # Color image
        interpolated = (
            Q00 * w00[:, None] +
            Q10 * w10[:, None] +
            Q01 * w01[:, None] +
            Q11 * w11[:, None]
        )

    output = np.zeros(
        (out_height, out_width) + image.shape[2:],
        dtype=np.float64
    )

    output_flat = output.reshape(
        (out_height * out_width,) + image.shape[2:]
    )

    output_flat[valid] = interpolated

    if np.issubdtype(image.dtype, np.integer):
        if pipeline_mode:
            output = np.rint(output)
        output = np.clip(output, 0, np.iinfo(image.dtype).max)

    output = output.astype(image.dtype)

    return output
