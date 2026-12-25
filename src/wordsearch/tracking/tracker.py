from wordsearch import backend
from collections import deque
import cv2
import numpy as np
import time
from wordsearch.config import ASPECT_WEIGHT
from wordsearch.detection.corners import order_corners_stable
from wordsearch.detection.layout import sampling_grid
from wordsearch.detection.perspective import warp_grid
from wordsearch.detection.pipeline import detect_grid
from wordsearch.preprocessing.pipeline import prepare_frame
from wordsearch.recognition.matching import classify_scores
from wordsearch.recognition.matching import match_grid
from wordsearch.recognition.pipeline import recognize_board
from wordsearch.recognition.segmentation import letter_grid_bounds
from wordsearch.recognition.segmentation import prepare_cells
from wordsearch.recognition.templates import get_templates
from wordsearch.search.words import search_words
from wordsearch.tracking.occlusion import occluded_cells
from wordsearch.tracking.optical_flow import consistent_points
from wordsearch.tracking.states import TrackingState


class GridTracker:

    def __init__(self, words, free=False):
        self.free = free  # B2: allow turning words
        self.words = tuple(words)
        self.frame_count = self.detections = self.reads = self.searches = 0
        self.board_id = 0
        self.reset()

    def reset(self):
        self.state = TrackingState.SEARCH
        self.quad = self.points = self.previous = None
        self.corner_ids = (1, 2, 3, 4)
        self.recent_corners = None
        self.last_shape = None
        self.rows = self.cols = self.cell = 0
        self.rotation = self.matrix = self.results = self.reference = None
        self.timings = {}
        self.last_searched = None
        self.occluded = None
        self.votes = deque(maxlen=5)
        self.last_read_frame = 0
        self.bounds = None
        self.measured = None
        self.confidence = self.margins = self.candidates = None
        self.mean_scores = self.accepted_frame = None
        self.stable = self.change_count = self.track_age = 0
        self.visible = 0.0
        self.error = self.blur = None
        self.inliers = 0
        self.reason = ""

    def seed(self, gray, scale):
        mask = np.zeros_like(gray)
        cv2.fillConvexPoly(mask, np.round(self.quad * scale).astype(np.int32), 255)
        self.points = cv2.goodFeaturesToTrack(gray, 140, 0.015, 5, mask=mask, blockSize=5)

    def locate(self, frame):
        return detect_grid(frame)

    def detect(self, frame, gray, scale):
        self.detections += 1
        grid, info = self.locate(frame)
        if grid is None:
            self.reason = info["reason"]
            return
        self.quad = grid["quad"]
        layout = grid["layout"]
        self.measured = layout.get("measured")
        self.rows, self.cols, self.cell = layout["n_rows"], layout["n_cols"], layout["cell"]
        # Match only the displayed IDs after a brief flow failure. The detector's
        # quad and its cell map must stay in the same coordinate system.
        if self.recent_corners is not None:
            lost_at, shape, previous = self.recent_corners
            if self.frame_count - lost_at <= 5 and shape == sorted((self.rows, self.cols)):
                aligned = order_corners_stable(self.quad, previous)
                edge = np.linalg.norm(previous - np.roll(previous, 1, axis=0), axis=1).mean()
                if np.linalg.norm(aligned - previous, axis=1).max() < .6 * edge:
                    start = int(np.argmin(np.linalg.norm(self.quad - aligned[0], axis=1)))
                    self.corner_ids = tuple(np.roll(self.corner_ids, start))
            self.recent_corners = None
        self.occluded = np.zeros((self.rows, self.cols), dtype=bool)
        self.board_id += 1
        self.previous = gray
        self.seed(gray, scale)
        self.state = TrackingState.LOCK

    def follow(self, gray, scale):

        if self.points is None or len(self.points) < 12:
            return "too few tracking points"
        before, after, failure = consistent_points(self.previous, gray, self.points)
        if failure:
            return failure

        if len(before) < 12:
            return "too few consistent points"

        transform, mask = backend.estimate_motion(before, after, 2.0)
        if transform is None or mask is None:
            return "homography estimation failed"
        inliers = mask.ravel().astype(bool)
        self.inliers = int(inliers.sum())
        if self.inliers < 12 or inliers.mean() < 0.55:
            return "too few homography inliers"

        old = self.quad * scale
        new = backend.project_points(old.reshape(-1, 1, 2), transform).reshape(4, 2)
        if not np.isfinite(new).all() or not cv2.isContourConvex(new):
            return "invalid grid geometry"
        old_area = abs(cv2.contourArea(old))
        new_area = abs(cv2.contourArea(new))
        support = cv2.contourArea(cv2.convexHull(before[inliers]))
        if not 0.55 * old_area < new_area < 1.8 * old_area or support < 0.10 * old_area:
            return "unstable grid geometry"

        projected = backend.project_points(before[inliers], transform)
        residual = (projected - after[inliers]) / scale
        self.error = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=2))))
        if not np.isfinite(self.error) or self.error > 3.0:
            return "high reprojection error"

        height, width = gray.shape
        boundary = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1],
                             [0, height - 1]], dtype=np.float32)
        intersection, _ = cv2.intersectConvexConvex(new, boundary)
        self.visible = float(np.clip(intersection / new_area, 0, 1))
        if self.visible < 0.70:
            return "too little of the grid is visible"

        motion = np.mean(np.linalg.norm((new - old) / scale, axis=1))
        self.stable = self.stable + 1 if motion < 2.5 else 0
        self.quad = new / scale
        self.previous = gray
        self.track_age += 1
        self.points = after[inliers]
        if len(self.points) < 55 or self.track_age % 12 == 0:
            self.seed(gray, scale)
        return ""

    def signature(self, patch):

        ink = cv2.adaptiveThreshold(patch, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 8)
        pixels = patch.reshape(self.rows, 16, self.cols, 16)
        levels = np.median(pixels, axis=(1, 3))
        return ink, levels

    def read(self, warped, signature):
        # Sample the current frame with the geometry saved at detection.
        warped = sampling_grid(dict(warped=warped, measured=self.measured, cell=self.cell))
        self.reads += 1
        if self.rotation is None:
            solution = recognize_board(warped, self.words, self.cell, self.free)
            self.searches += 4
            if solution["ambiguous"]:

                similarities = sorted(item["mean_similarity"] for item in solution["orientations"])
                if (solution["score"][0] or similarities[-1] < 0.85
                        or similarities[-1] - similarities[-2] < 0.025):
                    self.reason = "ambiguous orientation"
                    return
            self.rotation = solution["rotation"] // 90

        shapes, ratios = prepare_cells(warped, self.rows, self.cols, self.cell)
        turns = self.rotation
        shapes = np.rot90(np.rot90(shapes, turns), turns, axes=(2, 3))
        ratios = np.rot90(ratios, turns)
        if turns % 2:
            ratios = 1 / ratios
        scores = match_grid(shapes, ratios, *get_templates(), ASPECT_WEIGHT)
        self.vote(warped, signature, scores, np.any(shapes != 0, axis=(-2, -1)))

    def classify(self, mean_scores, empty):
        return classify_scores(mean_scores, empty)

    def grid_bounds(self, warped):
        return letter_grid_bounds(warped, self.rows, self.cols)

    def vote(self, warped, signature, scores, valid):
        self.last_read_frame = self.frame_count
        self.votes.append((scores, valid))
        if len(self.votes) < self.votes.maxlen:
            return

        # Use the same evidence for the winning letter and its alternatives.
        counts = sum(mask.astype(int) for _, mask in self.votes)
        total = sum(values * mask[..., None] for values, mask in self.votes)
        mean_scores = total / np.maximum(counts[..., None], 1)
        voted, confidence, margins, options = self.classify(mean_scores, counts < 3)
        if np.mean(voted == "?") > 0.10:
            self.reason = "waiting for a more consistent read"
            return

        if np.array_equal(voted, self.last_searched) or np.array_equal(voted, self.matrix):
            return
        self.last_searched = voted
        started = time.perf_counter()
        results = search_words(voted, self.words, confidence, margins, options, self.free)
        self.timings["search"] = (time.perf_counter() - started) * 1000
        self.searches += 1
        if self.results is not None:
            # Keep the current overlay unless the new reading improves it.
            def quality(items):
                return (sum(v["found"] for v in items.values()),
                        sum(v["status"] == "exact" for v in items.values()))
            if quality(results) <= quality(self.results):
                return
        self.results = results
        self.matrix = voted
        self.confidence, self.margins = confidence, margins
        self.candidates, self.mean_scores = options, mean_scores
        self.accepted_frame = self.frame_count
        self.bounds = self.grid_bounds(warped)
        if self.reference is None:
            self.reference = signature
        self.state = TrackingState.TRACK
        self.reason = ""

    def step(self, frame):
        start = time.perf_counter()
        self.frame_count += 1
        if self.last_shape != frame.shape[:2]:
            self.reset()
        elif self.state == TrackingState.LOST:
            previous = self.quad[np.argsort(self.corner_ids)]
            shape = sorted((self.rows, self.cols))
            changed = self.reason == "persistent board content change"
            self.reset()
            if not changed:
                self.recent_corners = (self.frame_count, shape, previous)
        self.last_shape = frame.shape[:2]
        raw, small = prepare_frame(frame)
        scale = np.array([small.shape[1] / raw.shape[1], small.shape[0] / raw.shape[0]],
                         dtype=np.float32)
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(small)

        prepared = time.perf_counter()
        self.timings = {"prep": (prepared - start) * 1000}
        if self.state == TrackingState.SEARCH:
            self.reason = ""
            self.detect(frame, gray, scale)
            self.timings["detect"] = (time.perf_counter() - prepared) * 1000
        else:
            self.reason = self.follow(gray, scale)
            self.timings["flow"] = (time.perf_counter() - prepared) * 1000
            if self.reason:
                self.state = TrackingState.LOST
            else:
                reading = time.perf_counter()
                self.update_reading(raw, small, scale)
                self.timings["update"] = (time.perf_counter() - reading) * 1000
        return {
            "timing_ms": self.timings, "frame": self.frame_count, "state": self.state.value,
            "ms": (time.perf_counter() - start) * 1000,
            "detections": self.detections, "reads": self.reads, "searches": self.searches,
            "inliers": self.inliers, "reprojection_px": self.error,
            "visible": self.visible, "blur": self.blur, "reason": self.reason,
        }

    def update_reading(self, raw, small, scale):
        preview, _, _ = warp_grid(small, self.quad * scale, self.cols * 16, self.rows * 16)

        interior = preview[4:-4, 4:-4]
        edge_energy = [float(cv2.Sobel(interior, cv2.CV_32F, dx, dy, ksize=1).var())
                       for dx, dy in ((2, 0), (0, 2))]
        self.blur = min(edge_energy)
        sharp = self.blur >= 14 and self.blur >= 0.15 * max(edge_energy)

        ready = self.stable >= 3 and self.visible >= 0.995 and sharp

        signature = self.signature(preview)
        if self.state == TrackingState.TRACK:
            self.occluded = occluded_cells(signature, self.reference)
            broad_change = self.occluded.mean() > 0.30
            self.change_count = self.change_count + 1 if ready and broad_change else 0
            if self.change_count >= 3:
                self.state = TrackingState.LOST
                self.reason = "persistent board content change"
            elif (ready and not self.occluded.any()
                  and self.frame_count - self.last_read_frame >= 5
                  and any(v["status"] != "exact" for v in self.results.values())):
                warped, _, _ = warp_grid(raw, self.quad, self.cols * self.cell, self.rows * self.cell)
                self.read(warped, signature)
            return

        if not ready:
            return

        self.state = TrackingState.READ
        warped, _, _ = warp_grid(raw, self.quad, self.cols * self.cell, self.rows * self.cell)
        self.read(warped, signature)


def track_board(frame, tracker):
    return tracker, tracker.step(frame)
