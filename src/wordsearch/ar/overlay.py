import cv2
import numpy as np
from wordsearch.ar.projection import project
from wordsearch.ar.status_bar import status_bar
from wordsearch.config import AR_COLORS
from wordsearch.tracking.states import TrackingState
from wordsearch.utils.geometry import planar_centers


class WordOverlay:

    def __init__(self):
        self.board_id = None
        self.quad = self.canvas = self.results = None
        self.path_index = 0

    def next_path(self):
        # "n" key: show the next alternative and force a redraw of the layer.
        self.path_index += 1
        self.results = None

    def build(self, tracker):
        rows, cols, cell = tracker.rows, tracker.cols, tracker.cell
        colors = np.zeros((rows * cell, cols * cell, 3), dtype=np.uint8)
        alpha = np.zeros(colors.shape[:2], dtype=np.uint8)
        indices = np.rot90(np.arange(rows * cols).reshape(rows, cols), tracker.rotation)
        centers = planar_centers(tracker.measured, tracker.bounds, rows, cols, cell)
        width = max(2, round(cell * 0.34))
        for i, result in enumerate(tracker.results.values()):
            color = AR_COLORS[i % len(AR_COLORS)]
            opacity = 84 if result["status"] == "uncertain" else 120
            matches = result["matches"]
            if tracker.free and matches:  # one path at a time per word
                matches = [matches[self.path_index % len(matches)]]
            for hit in matches:
                points = []
                for pos in hit["cells"]:
                    r, c = divmod(int(indices[pos]), cols)
                    points.append(tuple(centers[r, c].round().astype(int)))
                for image, value in ((colors, color), (alpha, opacity)):
                    cv2.polylines(image, [np.int32(points)], False, value, width, cv2.LINE_AA)
                    for center in (points[0], points[-1]):
                        cv2.circle(image, center, width // 2, value, -1, cv2.LINE_AA)
                if tracker.free and len(points) > 1:
                    # Direction marks: ring on the first letter, arrow into the last one.
                    # They are dark and opaque, and drawn so they do not hide the letters.
                    start, a, b = (np.array(p) for p in (points[0], points[-2], points[-1]))
                    tail, tip = (tuple((a + t * (b - a)).round().astype(int)) for t in (0.3, 0.75))
                    thick = max(1, cell // 20)
                    for image, value in ((colors, (40, 40, 40)), (alpha, 255)):
                        cv2.circle(image, tuple(start), round(cell * 0.4), value, thick, cv2.LINE_AA)
                        cv2.arrowedLine(image, tail, tip, value, thick, cv2.LINE_AA, tipLength=0.5)
        return np.dstack((colors, alpha))

    def draw(self, frame, tracker, elapsed_ms, debug=False, *, mirror=False):
        visible = tracker.quad is not None and tracker.state != TrackingState.LOST
        if visible and self.board_id == tracker.board_id and self.quad is not None:
            motion = np.mean(np.linalg.norm(self.quad - tracker.quad, axis=1))
            gain = float(np.clip(motion / 8, 0.55, 1.0))
            self.quad += gain * (tracker.quad - self.quad)
        else:
            self.quad = tracker.quad.copy() if visible else None
        self.board_id = tracker.board_id
        out = frame.copy()
        if visible and tracker.results is not None:
            if tracker.results is not self.results:
                self.canvas = self.build(tracker)
                self.results = tracker.results
            project(out, tracker, self.canvas, self.quad)
        if debug and self.quad is not None:
            cv2.polylines(out, [np.round(self.quad).astype(np.int32)], True, (50, 245, 100), 2)

        if mirror:
            out = cv2.flip(out, 1)
        status_bar(out, tracker, elapsed_ms, debug, self.path_index)
        return out
