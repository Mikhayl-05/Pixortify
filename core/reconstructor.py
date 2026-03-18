"""
Pixortify — Reconstructor + Metrics
====================================
Rebuilds PIL Image from reordered pixel array.
Computes MSE, PSNR, SSIM.
"""
from __future__ import annotations
import math
import numpy as np
from PIL import Image


def reconstruct(pixels: np.ndarray, size: tuple[int, int]) -> Image.Image:
    W, H = size
    if pixels.shape[0] != W * H:
        raise ValueError(f"Pixel count mismatch: {pixels.shape[0]} vs {W*H}")
    return Image.fromarray(pixels.reshape(H, W, 3).astype(np.uint8), "RGB")


def evaluate(result: Image.Image, target: Image.Image) -> dict:
    r = np.array(result.resize(target.size, Image.LANCZOS), dtype=np.float64)
    t = np.array(target, dtype=np.float64)
    mse  = float(np.mean((r - t) ** 2))
    psnr = 20 * math.log10(255) - 10 * math.log10(mse) if mse > 0 else float("inf")
    ssim = _ssim(r, t)
    return {
        "mse":  round(mse, 4),
        "psnr": round(psnr, 4),
        "ssim": round(ssim, 6),
    }


def _ssim(a, b, k1=0.01, k2=0.03, L=255.0):
    C1, C2 = (k1*L)**2, (k2*L)**2
    ma, mb  = a.mean(), b.mean()
    va, vb  = a.var(), b.var()
    cov     = float(np.mean((a-ma)*(b-mb)))
    num = (2*ma*mb+C1)*(2*cov+C2)
    den = (ma**2+mb**2+C1)*(va+vb+C2)
    return float(num/den)
