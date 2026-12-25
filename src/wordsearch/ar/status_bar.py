import cv2
import numpy as np
from wordsearch.config import AR_COLORS
from wordsearch.tracking.states import TrackingState


def status_bar(out, tracker, elapsed_ms, debug, path_index=0):
    title = f"{tracker.state.value}  |  {1000 / max(elapsed_ms, 0.01):.1f} FPS"
    lines = [(title, (255, 255, 255))]
    if debug:
        lines.append(("  ".join(f"{key} {ms:.1f}ms" for key, ms in tracker.timings.items()), (205, 215, 225)))
        error = "pending" if tracker.error is None else f"{tracker.error:.2f} px"
        lines.append((f"Detections {tracker.detections} | Reads {tracker.reads} | "
                      f"Inliers {tracker.inliers} | Error {error} {tracker.reason}", (205, 215, 225)))

    chips = []
    if tracker.state == TrackingState.TRACK and tracker.results is not None:
        for i, (word, result) in enumerate(tracker.results.items()):
            suffix = " ?" if result["status"] in ("uncertain", "ambiguous") else ""
            count = len(result["matches"])
            if tracker.free and count > 1:  # which alternative is shown, e.g. 1/2
                suffix = f" {path_index % count + 1}/{count}"
            color = AR_COLORS[i % len(AR_COLORS)] if result["found"] else (170, 175, 184)
            chips.append((word + suffix, color))
        count = sum(result["found"] for result in tracker.results.values())
        lines[0] = (f"{title}  |  Found {count}/{len(chips)}", lines[0][1])
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = float(np.clip(out.shape[1] / 1600, 0.38, 0.65))
    row_height = max(16, round(32 * scale))
    items = []
    x, row = 8, len(lines)
    for word, color in chips:
        size = cv2.getTextSize(word, font, scale, 1)[0][0] + 16
        if x > 8 and x + size > out.shape[1] - 8:
            x, row = 8, row + 1
        items.append((word, color, x, row))
        x += size
    rows = row + bool(chips)
    top = max(0, out.shape[0] - (rows * row_height + 8))
    cv2.rectangle(out, (0, top), (out.shape[1] - 1, out.shape[0] - 1), (42, 30, 22), -1)
    items[:0] = [(label, color, 8, i) for i, (label, color) in enumerate(lines)]
    for label, color, x, row in items:
        cv2.putText(out, label, (x, top + (row + 1) * row_height - 2),
                    font, scale, color, 1, cv2.LINE_AA)
