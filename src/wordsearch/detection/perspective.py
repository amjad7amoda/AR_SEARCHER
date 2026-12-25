from wordsearch import backend
import numpy as np


def warp_grid(image, quad, out_w, out_h, cal_H_inv=False):
    dst = np.array([
        [0, 0],
        [out_w - 1, 0],
        [out_w - 1, out_h - 1],
        [0, out_h - 1]
    ], dtype=np.float64)

    H = backend.perspective(quad.astype(np.float32), dst.astype(np.float32))
    warped = backend.warp(image, H, (out_w, out_h))

    H_inv = np.linalg.inv(H) if cal_H_inv else None
    return warped, H, H_inv
