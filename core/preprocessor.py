"""
Pixortify — Preprocessor
========================
Handles loading, aspect-ratio-aware resizing, and colour-space conversion.
Pure NumPy — no OpenCV dependency.
"""
from __future__ import annotations
import numpy as np
from PIL import Image, ImageFilter


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def compute_work_size(tgt_img: Image.Image, max_side: int) -> tuple[int, int]:
    """Return (W, H) that fits max_side while preserving target aspect ratio."""
    ow, oh = tgt_img.size
    if ow >= oh:
        w, h = max_side, max(1, round(oh * max_side / ow))
    else:
        h, w = max_side, max(1, round(ow * max_side / oh))
    return int(w), int(h)


def prepare(img: Image.Image, size: tuple[int, int],
            blur: float = 0.0,
            color_space: str = "LAB") -> dict:
    """
    Resize, optionally blur, convert colour space.

    Returns dict:
        rgb      : (H,W,3) uint8
        cs       : (H,W,3) float32  (colour space for matching)
        flat_rgb : (N,3)   uint8
        flat_cs  : (N,3)   float32
        size     : (W,H)
    """
    img = img.resize(size, Image.LANCZOS)
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
    rgb = np.asarray(img, dtype=np.uint8)
    cs  = _convert(rgb, color_space.upper())
    return {
        "rgb":      rgb,
        "cs":       cs,
        "flat_rgb": rgb.reshape(-1, 3),
        "flat_cs":  cs.reshape(-1, 3),
        "size":     size,
    }


# ─────────────────────────────────────────────────────────────
# Colour-space conversions (pure NumPy, no OpenCV)
# ─────────────────────────────────────────────────────────────

_M_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)
_D65   = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
_DELTA = 6.0 / 29.0


def _convert(rgb: np.ndarray, space: str) -> np.ndarray:
    if space == "RGB":
        return rgb.astype(np.float32)
    if space == "LAB":
        return _rgb_to_lab(rgb)
    if space == "HSV":
        return _rgb_to_hsv(rgb)
    raise ValueError(f"Unknown colour space: {space!r}")


def _f(t: np.ndarray) -> np.ndarray:
    out = np.empty_like(t)
    m   = t > _DELTA ** 3
    out[m]  = np.cbrt(t[m])
    out[~m] = t[~m] / (3 * _DELTA**2) + 4 / 29
    return out


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    lin = rgb.astype(np.float64) / 255.0
    m   = lin > 0.04045
    lin[m]  = ((lin[m] + 0.055) / 1.055) ** 2.4
    lin[~m] /= 12.92
    xyz = lin @ _M_XYZ.T / _D65
    f   = _f(xyz)
    L = 116 * f[..., 1] - 16
    A = 500 * (f[..., 0] - f[..., 1])
    B = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, A, B], axis=-1).astype(np.float32)


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    f    = rgb.astype(np.float32) / 255
    cmax = f.max(-1); cmin = f.min(-1); delta = cmax - cmin
    h = np.zeros(f.shape[:2], np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mr, mg, mb = (delta > 0) & (cmax == r), (delta > 0) & (cmax == g), (delta > 0) & (cmax == b)
    h[mr] = ((g[mr]-b[mr])/delta[mr]) % 6
    h[mg] = (b[mg]-r[mg])/delta[mg] + 2
    h[mb] = (r[mb]-g[mb])/delta[mb] + 4
    s = np.where(cmax > 0, delta / cmax, 0.0)
    return np.stack([h/6*255, s*255, cmax*255], -1).astype(np.float32)
