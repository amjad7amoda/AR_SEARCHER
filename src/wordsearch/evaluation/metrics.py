import cv2
import numpy as np
from wordsearch.detection.pipeline import detect_grid
from wordsearch.recognition.orientation import solve_orientation
from wordsearch.tracking.tracker import GridTracker


def calculate_psnr(reference, processed):

    mse = np.mean(
        (reference.astype(np.float64) -
         processed.astype(np.float64)) ** 2
    )

    if mse == 0:
        return float("inf")

    return 10 * np.log10((255 ** 2) / mse)


def test_frame(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    factor = min(1200 / image.shape[1], 690 / image.shape[0])
    image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    frame = np.full((720, 1280, 3), 235, np.uint8)
    y = (frame.shape[0] - image.shape[0]) // 2
    x = (frame.shape[1] - image.shape[1]) // 2
    frame[y:y + image.shape[0], x:x + image.shape[1]] = image
    return frame


def still_tracker(frame, words):
    tracker = GridTracker(words)
    logs = [tracker.step(frame) for _ in range(16)]
    return tracker, logs


def measure_read(frame, truth, words):
    grid, _ = detect_grid(frame)
    if grid is None:
        return None, 0.0
    layout = grid["layout"]
    answer = solve_orientation(grid["ocr_warped"], layout["n_rows"], layout["n_cols"], layout["cell"], words)
    matrix = answer["matrix"]
    cell_px = min(grid["cell_w_src"], grid["cell_h_src"])
    accuracy = 0.0 if answer["ambiguous"] or matrix.shape != truth.shape else np.mean(matrix == truth)
    return float(cell_px), float(accuracy)


def tilt_homography(angle, center, focal):

    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    x, y = center
    translate = np.array([[1., 0., -x], [0., 1., -y], [0., 0., 1.]])
    projection = np.array([[focal, 0., x], [0., focal, y], [0., 0., 1.]])
    plane = np.array([[c, 0., 0.], [0., 1., 0.], [-s, 0., focal]])
    return projection @ plane @ translate


def corner_rmse(projected, reference):
    """RMS Euclidean distance in pixels for four corresponding corners."""
    delta = np.asarray(projected, float).reshape(4, 2) - np.asarray(reference, float).reshape(4, 2)
    return float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))


def summarize_frames(logs):
    """Include input and rendering, exclude HighGUI display and key waits."""
    times = np.array([item["read_ms"] + item["total_ms"] for item in logs])
    return dict(frames=len(logs), median_fps=float(np.median(1000 / times)),
                detection_fraction=logs[-1]["detections"] / len(logs),
                tracked=sum(item["state"] == "TRACK" for item in logs))


def compare_images(custom_result, opencv_result):
    """Print error statistics and return the absolute difference per value."""
    custom_float = custom_result.astype(np.float64)
    opencv_float = opencv_result.astype(np.float64)

    abs_diff = np.abs(custom_float - opencv_float)

    mae = np.mean(abs_diff)
    rmse = np.sqrt(np.mean(abs_diff ** 2))
    max_error = np.max(abs_diff)
    within_tolerance = np.mean(abs_diff <= 2) * 100

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"Maximum Absolute Error: {max_error:.2f}")
    print(f"Values within tolerance (2): {within_tolerance:.2f}%")

    return abs_diff
