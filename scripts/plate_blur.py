"""Blur licence plates in car photos used for figures and videos (display only; models never see these images).

Most DVM-CAR photos already have the plate blurred, but some do not. Heuristic (no extra dependency): inside the car silhouette, in
the lower 65% of the photo, find bright rectangles with a plate-like aspect ratio (2.2-7) and width (12-50% of the photo)
that contain dark, high-contrast strokes (characters), and Gaussian-blur them. False positives are harmless (dealer plates,
already-blurred plates); on a random sample of 40 photos it caught every readable plate.
"""
import cv2
import numpy as np


def plate_boxes(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = g.shape
    fg = cv2.morphologyEx((g < 240).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(fg)
    if cnts:
        cv2.drawContours(hull, [cv2.convexHull(max(cnts, key=cv2.contourArea))], -1, 1, -1)
    hull = cv2.erode(hull, np.ones((5, 5), np.uint8))
    out = []
    for thr in (170, 150):
        m = cv2.morphologyEx(((g > thr) & (hull > 0)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            x, y, w, h = cv2.boundingRect(c)
            if not (2.2 < w / max(h, 1) < 7 and 0.12 * W < w < 0.5 * W and y > 0.35 * H):
                continue
            roi = g[y:y + h, x:x + w]
            if (roi < 90).mean() > 0.05 and cv2.Canny(roi, 80, 200).mean() / 255 > 0.08 and cv2.contourArea(c) > 0.55 * w * h:
                out.append((x, y, w, h))
        if out:
            break
    return out


def blur_plates(rgb):
    """rgb: HxWx3 uint8 array. Returns a copy with detected plates blurred."""
    rgb = np.ascontiguousarray(rgb).copy()
    for x, y, w, h in plate_boxes(rgb):
        p = max(3, h // 4)
        x0, y0, x1, y1 = max(0, x - p), max(0, y - p), min(rgb.shape[1], x + w + p), min(rgb.shape[0], y + h + p)
        k = max(15, (w // 3) | 1)
        rgb[y0:y1, x0:x1] = cv2.GaussianBlur(rgb[y0:y1, x0:x1], (k, k), 0)
    return rgb
