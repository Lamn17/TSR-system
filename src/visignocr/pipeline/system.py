from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
from PIL import Image

PLATE_MARGIN = 0.25


def order_quad(pts) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = p.sum(1), p[:, 1] - p[:, 0]
    out = np.stack([p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]])
    if len({tuple(x) for x in out.tolist()}) < 4:
        c = p.mean(0); ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]); p = p[np.argsort(ang)]
        start = (p.sum(1)).argmin(); out = np.roll(p, -start, axis=0)
    return out


def grow_quad(q: np.ndarray, mx: float = 0.05, my: float = 0.15) -> np.ndarray:
    tl, tr, br, bl = q
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr), 1.0)
    ux = (tr - tl) / max(np.linalg.norm(tr - tl), 1e-6); uy = (bl - tl) / max(np.linalg.norm(bl - tl), 1e-6)
    dx, dy = ux * h * mx, uy * h * my
    return np.stack([tl - dx - dy, tr + dx - dy, br + dx + dy, bl - dx + dy]).astype(np.float32)


def cut_line(image: np.ndarray, quad) -> Image.Image:
    q = grow_quad(order_quad(quad))
    tl, tr, br, bl = q
    w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))); h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    w, h = max(w, 2), max(h, 2)
    m = cv2.getPerspectiveTransform(q, np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32))
    crop = Image.fromarray(cv2.warpPerspective(image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    if crop.height > 1.5 * crop.width:
        crop = crop.transpose(Image.Transpose.ROTATE_90)
    return crop


def expand_box(x0, y0, x1, y1, f, w, h):
    px, py = (x1 - x0) * f, (y1 - y0) * f
    return max(0, int(x0 - px)), max(0, int(y0 - py)), min(w, int(np.ceil(x1 + px))), min(h, int(np.ceil(y1 + py)))


@dataclass
class PlateResult:
    box: tuple
    score: float
    lines: list = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(l["text"] for l in self.lines)


class SignReader:
    def __init__(self, plate_detector: Callable, line_detector: Callable, recogniser: Callable):
        self.plate_detector, self.line_detector, self.recogniser = plate_detector, line_detector, recogniser

    def read_plate(self, image: np.ndarray, box, score: float = 1.0, line_quads=None) -> PlateResult:
        H, W = image.shape[:2]
        if line_quads is None:
            cx0, cy0, cx1, cy1 = expand_box(*box[:4], PLATE_MARGIN, W, H)
            crop = image[cy0:cy1, cx0:cx1]
            if crop.size == 0: return PlateResult(tuple(box[:4]), score)
            quads = [np.asarray(q, np.float32) + [cx0, cy0] for q, _ in self.line_detector(crop)]
        else:
            quads = [np.asarray(q, np.float32) for q in line_quads]
        quads = sorted(quads, key=lambda q: float(np.mean(q[:, 1])))
        crops = [cut_line(image, q) for q in quads]
        texts = self.recogniser(crops) if crops else []
        return PlateResult(tuple(box[:4]), score, [{"quad": q.tolist(), "text": t} for q, t in zip(quads, texts) if t.strip()])

    def __call__(self, image: np.ndarray) -> list[PlateResult]:
        return [self.read_plate(image, b[:4], b[4]) for b in self.plate_detector(image)]


def iou(a, b) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
