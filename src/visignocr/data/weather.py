from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

TYPES = ["night", "glare", "fog", "rain", "motion_blur", "low_contrast", "overexposure", "shadow"]


def _arr(im): return np.asarray(im.convert("RGB"), np.float32)
def _img(a): return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def night(im, s, rng):
    a = _arr(im) * (1 - 0.8 * s); a += rng.normal(0, 4 + 14 * s, a.shape)
    a[..., 2] *= 1 - 0.15 * s
    return _img(a)


def glare(im, s, rng):
    a = _arr(im); h, w = a.shape[:2]; cx, cy = rng.uniform(0, w), rng.uniform(-0.2 * h, 1.2 * h)
    yy, xx = np.mgrid[0:h, 0:w]; r = max(w, h) * (0.15 + 0.5 * s)
    g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))[..., None]
    return _img(a * (1 - 0.6 * s * g) + 255 * 0.9 * s * g)


def fog(im, s, rng):
    a = _arr(im); airlight = rng.uniform(170, 235)
    t = 1 - 0.75 * s
    return _img(a * t + airlight * (1 - t))


def rain(im, s, rng):
    a = _arr(im); h, w = a.shape[:2]; n = int((0.002 + 0.02 * s) * h * w)
    streaks = np.zeros((h, w), np.float32)
    ys, xs = rng.integers(0, h, n), rng.integers(0, w, n); L = max(2, int(h * (0.1 + 0.3 * s)))
    for y, x in zip(ys, xs):
        for k in range(L):
            yy, xx = y + k, x + k // 3
            if 0 <= yy < h and 0 <= xx < w: streaks[yy, xx] = 1
    a = a * (1 - 0.25 * s) + 40 * s
    a = a * (1 - 0.5 * streaks[..., None]) + 220 * 0.5 * streaks[..., None]
    return _img(a).filter(ImageFilter.GaussianBlur(0.3 + 0.7 * s))


def motion_blur(im, s, rng):
    k = max(1, int(1 + 8 * s)); a = _arr(im); out = np.zeros_like(a)
    for i in range(k): out += np.roll(a, i - k // 2, axis=1)
    return _img(out / k)


def low_contrast(im, s, rng):
    a = _arr(im); m = a.mean(); return _img(m + (a - m) * (1 - 0.8 * s))


def overexposure(im, s, rng):
    a = _arr(im); return _img(a * (1 + 1.2 * s) + 30 * s)


def shadow(im, s, rng):
    a = _arr(im); h, w = a.shape[:2]; x0 = rng.uniform(-0.3, 0.7) * w; slope = rng.uniform(-1.5, 1.5)
    yy, xx = np.mgrid[0:h, 0:w]; mask = (xx > x0 + slope * (yy - h / 2)).astype(np.float32)
    if rng.random() < 0.5: mask = 1 - mask
    mask = np.asarray(_img(mask[..., None].repeat(3, -1) * 255).filter(ImageFilter.GaussianBlur(2)), np.float32)[..., :1] / 255
    return _img(a * (1 - 0.65 * s * mask))


FUNCS = dict(zip(TYPES, [night, glare, fog, rain, motion_blur, low_contrast, overexposure, shadow]))


def apply(im: Image.Image, kind: str, severity: float, rng: np.random.Generator) -> Image.Image:
    return FUNCS[kind](im, float(np.clip(severity, 0, 1)), rng)


SEEN = ["night", "glare", "motion_blur", "low_contrast"]
HELD_OUT = [t for t in TYPES if t not in SEEN]


def random_condition(im: Image.Image, rng: np.random.Generator, p: float = 0.7, max_k: int = 2, types=None):
    cond = np.zeros(len(TYPES), np.float32); types = list(types) if types else TYPES
    if rng.random() > p: return im, cond
    for kind in rng.choice(types, size=int(rng.integers(1, min(max_k, len(types)) + 1)), replace=False):
        s = float(rng.uniform(0.2, 1.0)); im = apply(im, kind, s, rng); cond[TYPES.index(kind)] = s
    return im, cond


N_PHYS = 3
PHYS_CLEAN = np.array([0.0, np.log(1e-3), 0.0], np.float32)
BLUR_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def _gray48(im):
    h = 48; w = max(8, int(round(im.width * h / max(im.height, 1))))
    return np.asarray(im.convert("L").resize((w, h), Image.Resampling.BILINEAR), np.float32) / 255.0


def degradation_params(clean: Image.Image, degraded: Image.Image) -> np.ndarray:
    x, y = _gray48(clean), _gray48(degraded)
    if x.shape != y.shape: y = np.asarray(Image.fromarray((y * 255).astype(np.uint8)).resize(x.shape[::-1]), np.float32) / 255.0
    best = None; xi = Image.fromarray((x * 255).astype(np.uint8))
    for s in BLUR_GRID:
        xb = x if s == 0 else np.asarray(xi.filter(ImageFilter.GaussianBlur(s)), np.float32) / 255.0
        xm, ym = xb.mean(), y.mean(); vx = ((xb - xm) ** 2).mean()
        a = ((xb - xm) * (y - ym)).mean() / vx if vx > 1e-8 else 0.0
        r = y - ym - a * (xb - xm); e = float((r ** 2).mean())
        if best is None or e < best[0] - 1e-7: best = (e, a, s)
    e, a, s = best
    return np.array([np.log(np.clip(a, 0.02, 1.5)), np.log(max(np.sqrt(e), 1e-3)), s], np.float32)


def random_condition_phys(im: Image.Image, rng: np.random.Generator, p: float = 0.7, max_k: int = 2, types=None):
    out, cond = random_condition(im, rng, p, max_k, types)
    phys = PHYS_CLEAN if cond.sum() == 0 else degradation_params(im, out)
    return out, np.concatenate([cond, phys]).astype(np.float32)
