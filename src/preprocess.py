"""
preprocess.py
Classical image processing that makes the waterline easier to see.
Used by the preview script now, and later by training (same functions = same input).

All functions take / return numpy arrays with values 0..255 (uint8).
"""
import cv2
import numpy as np
from PIL import Image


def to_gray(rgb):
    """3 colour channels -> 1 brightness channel (water has no colour)."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def clahe(gray, clip=3.0, tiles=8):
    """Contrast boost in small tiles (8 x 8 regions), limited so noise is not over-boosted."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)


def horizontal_edges(gray):
    """Sobel-y: reacts to brightness changes from top to bottom -> horizontal lines (waterline)."""
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)                   # remove pixel noise first
    edges = np.abs(cv2.Sobel(smooth, cv2.CV_32F, dx=0, dy=1, ksize=3))
    top = np.percentile(edges, 99) + 1e-6                        # strongest 1 % -> white
    return np.clip(edges / top * 255, 0, 255).astype(np.uint8)


def adaptive_threshold(gray):
    """Black/white with a different cut-off for every 31 x 31 neighbourhood (handles uneven light)."""
    return cv2.adaptiveThreshold(clahe(gray), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 5)


def canny(gray):
    """Thin connected edges in all directions (two thresholds: 50 weak, 150 strong)."""
    return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)


def three_views(img):
    """
    PIL RGB crop -> PIL image whose 3 channels are
      grayscale, CLAHE, horizontal edges
    (option B: keep the normal picture AND highlight the waterline).
    """
    gray = to_gray(np.asarray(img.convert("RGB")))
    stacked = np.dstack([gray, clahe(gray), horizontal_edges(gray)])
    return Image.fromarray(stacked)
