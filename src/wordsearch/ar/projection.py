from wordsearch import backend
import numpy as np


def project(out, tracker, layer, quad):
    if tracker.occluded.any():
        layer = layer.copy()
        hidden = np.repeat(np.repeat(tracker.occluded, tracker.cell, axis=0),
                           tracker.cell, axis=1)
        layer[hidden] = 0

    height, width = layer.shape[:2]
    corners = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1],
                        [0, height - 1]], dtype=np.float32)
    x0, y0 = np.maximum(0, np.floor(quad.min(axis=0)).astype(int))
    x1, y1 = np.minimum((out.shape[1], out.shape[0]),
                        np.ceil(quad.max(axis=0)).astype(int) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    local = (quad - np.array([x0, y0], dtype=np.float32)).astype(np.float32)
    inverse = backend.perspective(corners, local)
    projected = backend.warp(layer, inverse, (int(x1 - x0), int(y1 - y0)))
    roi = out[y0:y1, x0:x1]
    active = projected[:, :, 3] != 0
    if active.any():
        opacity = projected[:, :, 3][active, None].astype(np.float32) / 255
        roi[active] = np.round(roi[active] * (1 - opacity) + projected[:, :, :3][active] * opacity)
