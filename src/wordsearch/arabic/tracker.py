"""B1 recognition with the same tracking, occlusion and voting loop as English."""
from collections import Counter, deque

import cv2
import numpy as np

from wordsearch.detection.layout import sampling_grid
from wordsearch.tracking.tracker import GridTracker
from .detection import detect_arabic_grid
from .reader import classify_board, score_board
from .solver import solve_arabic_grid


class ArabicGridTracker(GridTracker):
    
    def reset(self):
        super().reset()
        self.dot_votes = deque(maxlen=self.votes.maxlen)
        self.bilateral = False
        self.last_board = None

    def locate(self, frame):
        grid, info = detect_arabic_grid(frame)
        self.bilateral = info.get("bilateral", False)
        return grid, info

    def grid_bounds(self, warped):
        # Arabic crops keep the entire cell, without English profile alignment.
        return None

    def read(self, warped, signature):
        if self.bilateral:
            warped = cv2.bilateralFilter(warped, 5, 25, 25)
        board = sampling_grid(dict(warped=warped, measured=self.measured, cell=self.cell))
        self.reads += 1
        if self.rotation is None:
            layout = dict(n_rows=self.rows, n_cols=self.cols, cell=self.cell)
            solution = solve_arabic_grid({"ocr_warped": board, "cell_map": layout}, self.words)
            self.searches += 4
            if solution["ambiguous"] and not self.free:
                self.reason = "ambiguous orientation"
                return
            self.rotation = solution["rotation"] // 90
            scores, dots = solution["scores"], solution["dots"]
        elif np.array_equal(self.last_board, board):
            scores, dots = self.votes[-1][0], self.dot_votes[-1]
        else:
            scores, dots = score_board(np.rot90(board, self.rotation), self.cell)
        self.last_board = board
        self.dot_votes.append(dots)
        self.vote(board, signature, scores, np.any(scores != 0, axis=-1))

    def classify(self, mean_scores, empty):
        marks = {}
        for pos in np.ndindex(empty.shape):
            votes = Counter(d[pos] for d, (_, valid) in zip(self.dot_votes, self.votes) if valid[pos])
            marks[pos] = votes.most_common(1)[0][0] if votes else None
        voted, confidence, options = classify_board(np.where(empty[..., None], 0, mean_scores), marks)
        top = np.sort(mean_scores, axis=-1)
        margins = np.where(empty, 0, top[..., -1] - top[..., -2])
        return voted, confidence, margins, options
