import cv2
import numpy as np


def consistent_points(previous, gray, points):
    settings = {"winSize": (21, 21), "maxLevel": 3}

    moved, forward, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, **settings)
    if moved is None:
        return None, None, "forward flow failed"

    returned, backward, _ = cv2.calcOpticalFlowPyrLK(gray, previous, moved, None, **settings)
    if returned is None:
        return None, None, "backward flow failed"

    good = (forward.ravel() == 1) & (backward.ravel() == 1)
    good &= np.linalg.norm(returned - points, axis=2).ravel() < 1.1
    before, after = points[good], moved[good]

    return before, after, ""
