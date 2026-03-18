"""
Pixortify — Pipeline
===================
Orchestrates preprocessing → matching → reconstruction.
Supports:
  • Aspect-ratio-aware sizing
  • Real-time frame callback (called with intermediate PIL images)
  • Reset / cancel
  • All matching modes
"""
from __future__ import annotations

import time
import numpy as np
import threading
from dataclasses import dataclass, field
from typing import Callable

from PIL import Image

from .preprocessor  import load_image, compute_work_size, prepare
from .matcher       import match_pixels, GPU_BACKEND
from .reconstructor import reconstruct, evaluate


# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────

@dataclass
class Config:
    max_side:    int   = 256
    color_space: str   = "LAB"   # LAB | RGB | HSV
    blur:        float = 0.0
    mode:        str   = "balanced"   # fast | balanced | insane | patch
    batch_size:  int   = 3000
    n_threads:   int   = 4
    patch_size:  int   = 8            # 8 or 16
    run_eval:    bool  = True


# ─────────────────────────────────────────────────────────────
# Result
# ─────────────────────────────────────────────────────────────

@dataclass
class Result:
    image:    Image.Image
    metrics:  dict  = field(default_factory=dict)
    log:      list  = field(default_factory=list)
    elapsed:  float = 0.0
    out_size: tuple = (0, 0)
    gpu_used: str   = "cpu"


# ─────────────────────────────────────────────────────────────
# Cancel token
# ─────────────────────────────────────────────────────────────

class CancelToken:
    def __init__(self): self._cancelled = False
    def cancel(self):   self._cancelled = True
    @property
    def cancelled(self): return self._cancelled


# ─────────────────────────────────────────────────────────────
# Aspect-ratio helper (also exported for GUI preview)
# ─────────────────────────────────────────────────────────────

def calc_work_size(tgt_path: str, max_side: int) -> tuple[int, int]:
    img = load_image(tgt_path)
    return compute_work_size(img, max_side)


# ─────────────────────────────────────────────────────────────
# Main run
# ─────────────────────────────────────────────────────────────

def run(
    src_path:    str,
    tgt_path:    str,
    cfg:         Config | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    log_cb:      Callable[[str], None]        | None = None,
    frame_cb:    Callable[[Image.Image], None]| None = None,
    cancel:      CancelToken | None = None,
) -> Result:
    """
    Full PRIR pipeline.

    frame_cb  — called with current PIL Image for real-time preview
    cancel    — set cancel.cancel() from another thread to abort
    """
    if cfg is None:
        cfg = Config()

    log: list[str] = []
    t0 = time.perf_counter()

    def _log(msg: str):
        log.append(msg)
        if log_cb: log_cb(msg)

    def _prog(p: float, msg: str = ""):
        if progress_cb: progress_cb(float(p), msg)

    def _check_cancel():
        if cancel and cancel.cancelled:
            raise InterruptedError("Process cancelled by user.")

    # ── Info ──────────────────────────────────────────────────
    _log(f"[Pipeline] GPU backend: {GPU_BACKEND}")
    _log(f"[Pipeline] Mode={cfg.mode}  ColorSpace={cfg.color_space}  "
         f"MaxSide={cfg.max_side}  Batch={cfg.batch_size}")

    # ── 1. Compute work size ──────────────────────────────────
    src_img = load_image(src_path)
    tgt_img = load_image(tgt_path)
    work_size = compute_work_size(tgt_img, cfg.max_side)
    W, H      = work_size
    _log(f"[Pipeline] Work size: {W}×{H}  ({W*H:,} pixels)")
    _check_cancel()

    # ── 2. Preprocess ─────────────────────────────────────────
    _prog(0.02, "Preprocessing source…")
    src = prepare(src_img, work_size, cfg.blur, cfg.color_space)
    _log(f"[Preprocess] Source ready: {work_size}")

    _prog(0.06, "Preprocessing target…")
    tgt = prepare(tgt_img, work_size, cfg.blur, cfg.color_space)
    _log(f"[Preprocess] Target ready: {work_size}")
    _check_cancel()

    # ── 3. Match ──────────────────────────────────────────────
    _prog(0.10, f"Matching [{cfg.mode}]…")

    def mprog(p: float):
        _prog(0.10 + p * 0.78, f"Matching… {int(p*100)}%")
        _check_cancel()

    # frame_cb adapter: matcher sends (flat_rgb, w, h), pipeline sends PIL Image
    def _matcher_frame(flat_rgb: "np.ndarray", w: int, h: int):
        try:
            from PIL import Image as _PIL
            img = _PIL.fromarray(flat_rgb.reshape(h, w, 3).astype("uint8"), "RGB")
            if frame_cb:
                frame_cb(img)
        except Exception:
            pass

    reordered = match_pixels(
        src_flat    = src["flat_cs"],
        tgt_flat    = tgt["flat_cs"],
        src_rgb     = src["flat_rgb"],
        mode        = cfg.mode,
        batch_size  = cfg.batch_size,
        n_threads   = cfg.n_threads,
        patch_size  = cfg.patch_size,
        img_w       = W,
        img_h       = H,
        progress_cb = mprog,
        log_cb      = _log,
        frame_cb    = _matcher_frame,
    )
    _check_cancel()

    # ── 4. Reconstruct ────────────────────────────────────────
    _prog(0.90, "Reconstructing image…")
    result_img = reconstruct(reordered, work_size)
    _log(f"[Reconstruct] Output: {W}×{H}")

    if frame_cb:
        frame_cb(result_img.copy())

    # ── 5. Evaluate ───────────────────────────────────────────
    metrics: dict = {}
    if cfg.run_eval:
        _prog(0.94, "Computing metrics…")
        tgt_pil = Image.fromarray(tgt["rgb"], "RGB")
        metrics  = evaluate(result_img, tgt_pil)
        _log(f"[Metrics] MSE={metrics['mse']}  "
             f"PSNR={metrics['psnr']} dB  SSIM={metrics['ssim']}")

    elapsed = time.perf_counter() - t0
    _log(f"[Pipeline] ✅ Completed in {elapsed:.2f}s")
    _prog(1.0, f"Done! ({elapsed:.2f}s)")

    return Result(
        image    = result_img,
        metrics  = metrics,
        log      = log,
        elapsed  = elapsed,
        out_size = work_size,
        gpu_used = GPU_BACKEND,
    )
