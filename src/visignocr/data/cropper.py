from __future__ import annotations

import cv2
import numpy as np


def rectify_quad(image: np.ndarray, quad, margin_ratio: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(quad, dtype=np.float32)
    if points.shape != (4, 2):
        raise ValueError("quad must be four [x, y] points ordered clockwise from top-left")
    tl, tr, br, bl = points
    width = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    if width < 2 or height < 2:
        raise ValueError("quadrilateral is degenerate or too small")
    margin = max(1, int(round(height * margin_ratio)))
    src = points
    dst = np.array([[margin, margin], [width - 1 + margin, margin],
                    [width - 1 + margin, height - 1 + margin], [margin, height - 1 + margin]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    crop = cv2.warpPerspective(image, matrix, (width + 2 * margin, height + 2 * margin),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return crop, matrix
