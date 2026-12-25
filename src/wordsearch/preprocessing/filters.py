import cv2
import numpy as np


FILTERS = {"Gaussian": lambda x: cv2.GaussianBlur(x,(5,5),0),
           "Median": lambda x: cv2.medianBlur(x,5),
           "Bilateral": lambda x: cv2.bilateralFilter(x,7,50,50)}


def motion_blur(gray, length=17):
    return cv2.filter2D(gray, -1, np.ones((1, length), np.float32) / length)
