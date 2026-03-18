"""
Pixortify — Bijective Matcher (v3.1)
====================================
GUARANTEE: every source pixel used EXACTLY ONCE (bijective/permutation mapping).

Added: frame_cb — called every N batches with partial numpy array for real-time preview.
"""
from __future__ import annotations

import time
import threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.spatial import cKDTree
from typing import Callable


# ─────────────────────────────────────────────────────────────
# GPU detection
# ─────────────────────────────────────────────────────────────

def _detect_gpu() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "torch"
    except ImportError:
        pass
    try:
        import cupy as cp
        cp.zeros(1)
        return "cupy"
    except Exception:
        pass
    return "cpu"

GPU_BACKEND = _detect_gpu()


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def match_pixels(
    src_flat:    np.ndarray,
    tgt_flat:    np.ndarray,
    src_rgb:     np.ndarray,
    mode:        str  = "balanced",
    batch_size:  int  = 3000,
    n_threads:   int  = 4,
    patch_size:  int  = 8,
    img_w:       int  = 0,
    img_h:       int  = 0,
    progress_cb: Callable[[float], None]          | None = None,
    log_cb:      Callable[[str], None]            | None = None,
    frame_cb:    Callable[[np.ndarray, int, int], None] | None = None,
) -> np.ndarray:
    """
    Returns (N,3) uint8 bijective permutation of src_rgb.
    frame_cb(partial_rgb_flat, img_w, img_h) — called with partial result each batch.
    """
    N    = len(tgt_flat)
    mode = mode.lower()
    t0   = time.time()

    _log(log_cb, f"[Matcher] Mode={mode}  N={N:,}  GPU={GPU_BACKEND}  Threads={n_threads}")

    if mode == "fast":
        indices = _fast(src_flat, tgt_flat, progress_cb, log_cb)
    elif mode == "balanced":
        indices = _balanced(src_flat, tgt_flat, batch_size, progress_cb, log_cb, frame_cb, src_rgb, img_w, img_h)
    elif mode == "insane":
        indices = _insane(src_flat, tgt_flat, batch_size, n_threads, progress_cb, log_cb, frame_cb, src_rgb, img_w, img_h)
    elif mode == "patch":
        indices = _patch(src_flat, tgt_flat, src_rgb, img_w, img_h,
                         patch_size, batch_size, progress_cb, log_cb, frame_cb)
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    _verify_bijection(indices, N, log_cb)
    _log(log_cb, f"[Matcher] Done in {time.time()-t0:.2f}s ✅")
    _cb(progress_cb, 1.0)
    return src_rgb[indices]


# ─────────────────────────────────────────────────────────────
# Bijection verification + repair
# ─────────────────────────────────────────────────────────────

def _verify_bijection(indices: np.ndarray, N: int, log_cb):
    unique = np.unique(indices)
    if len(unique) != N:
        missing = N - len(unique)
        _log(log_cb, f"[Warning] {missing} source pixels unused — repairing…")
        indices[:] = _repair_bijection(indices, N)
    else:
        _log(log_cb, f"[Bijection] ✅ Perfect bijection: {N:,} pixels, each used exactly once.")


def _repair_bijection(indices: np.ndarray, N: int) -> np.ndarray:
    seen      = np.zeros(N, dtype=bool)
    result    = indices.copy()
    duplicate = []
    for i, idx in enumerate(indices):
        if seen[idx]:
            duplicate.append(i)
        else:
            seen[idx] = True
    unused = np.where(~seen)[0]
    for pos, src_idx in zip(duplicate, unused):
        result[pos] = src_idx
    return result


# ─────────────────────────────────────────────────────────────
# Real-time frame helper
# ─────────────────────────────────────────────────────────────

def _emit_frame(frame_cb, result: np.ndarray, img_w: int, img_h: int):
    """Send partial result to frame_cb if available."""
    if frame_cb is None or img_w == 0 or img_h == 0:
        return
    try:
        frame_cb(result.copy(), img_w, img_h)
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────
# FAST
# ─────────────────────────────────────────────────────────────

def _fast(src_flat, tgt_flat, pcb, lcb) -> np.ndarray:
    N = len(tgt_flat)
    _log(lcb, f"[Fast] Sorting {N:,} pixels by luminance…")
    _cb(pcb, 0.1)
    src_order = np.argsort(src_flat[:, 0])
    tgt_order = np.argsort(tgt_flat[:, 0])
    _cb(pcb, 0.7)
    result = np.empty(N, dtype=np.int64)
    result[tgt_order] = src_order
    _log(lcb, "[Fast] ✅ Sort-based bijection complete.")
    _cb(pcb, 0.95)
    return result


# ─────────────────────────────────────────────────────────────
# BALANCED
# ─────────────────────────────────────────────────────────────

def _balanced(src_flat, tgt_flat, batch_size, pcb, lcb,
              frame_cb=None, src_rgb=None, img_w=0, img_h=0) -> np.ndarray:
    N = len(tgt_flat)
    K = min(64, N)

    _log(lcb, f"[Balanced] Building KD-Tree ({N:,} pts)…")
    _cb(pcb, 0.04)
    t0   = time.time()
    tree = cKDTree(src_flat)
    _log(lcb, f"[Balanced] KD-Tree ready in {time.time()-t0:.2f}s")
    _cb(pcb, 0.15)

    n_batches   = max(1, (N + batch_size - 1) // batch_size)
    all_matches = np.empty((N, K), dtype=np.int64)
    _log(lcb, f"[Balanced] Querying k={K} candidates × {n_batches} batches…")
    t1 = time.time()

    # Partial result array for real-time preview (fill with src_rgb initially)
    partial_indices = np.arange(N, dtype=np.int64)  # identity mapping as placeholder

    for b in range(n_batches):
        lo, hi = b * batch_size, min((b + 1) * batch_size, N)
        _, idxs = tree.query(tgt_flat[lo:hi], k=K, workers=1)
        all_matches[lo:hi] = np.atleast_2d(idxs) if K > 1 else idxs.reshape(-1, 1)

        elapsed = time.time() - t1
        rate    = hi / max(elapsed, 1e-6)
        eta     = (N - hi) / max(rate, 1)
        prog    = 0.15 + 0.55 * (b + 1) / n_batches
        _cb(pcb, prog)
        _log(lcb, f"[Balanced] Batch {b+1}/{n_batches}  ({hi:,}/{N:,} px)  ETA {eta:.1f}s")

        # Emit partial frame: for queried portion use best candidate,
        # for unqueried portion use source pixel at same position
        if frame_cb is not None and src_rgb is not None:
            partial_indices[lo:hi] = all_matches[lo:hi, 0]
            _emit_frame(frame_cb, src_rgb[partial_indices], img_w, img_h)

    _log(lcb, f"[Balanced] Queries done in {time.time()-t1:.2f}s")
    _cb(pcb, 0.72)

    _log(lcb, "[Balanced] De-duplicating (vectorised)…")
    result, available = _dedup_vectorised(all_matches, N, K, pcb, 0.72, 0.94, lcb)

    unresolved = np.where(result == -1)[0]
    if len(unresolved):
        unused = np.where(available)[0]
        assign = unused[np.arange(len(unresolved)) % max(len(unused), 1)]
        result[unresolved] = assign
        available[assign]  = False
        _log(lcb, f"[Balanced] Fallback resolved {len(unresolved):,} px")

    _cb(pcb, 0.97)
    return result


# ─────────────────────────────────────────────────────────────
# INSANE
# ─────────────────────────────────────────────────────────────

def _insane(src_flat, tgt_flat, batch_size, n_threads, pcb, lcb,
            frame_cb=None, src_rgb=None, img_w=0, img_h=0) -> np.ndarray:
    N = len(tgt_flat)
    K = min(32, N)

    _log(lcb, f"[Insane] Building KD-Tree ({N:,} pts)…")
    _cb(pcb, 0.04)
    tree = cKDTree(src_flat)
    _log(lcb, f"[Insane] KD-Tree ready. Parallel query: {n_threads} threads…")
    _cb(pcb, 0.12)

    chunks      = [(lo, min(lo + batch_size, N)) for lo in range(0, N, batch_size)]
    all_matches = np.empty((N, K), dtype=np.int64)
    done        = [0]
    lock        = threading.Lock()
    t0          = time.time()

    partial_indices = np.arange(N, dtype=np.int64)

    def _query(lo, hi):
        _, idxs = tree.query(tgt_flat[lo:hi], k=K, workers=1)
        return lo, hi, np.atleast_2d(idxs) if K > 1 else idxs.reshape(-1, 1)

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        futs = {pool.submit(_query, lo, hi): (lo, hi) for lo, hi in chunks}
        for fut in as_completed(futs):
            lo, hi, idxs = fut.result()
            all_matches[lo:hi] = idxs
            with lock:
                done[0] += 1
                prog = 0.12 + 0.58 * done[0] / len(chunks)
            _cb(pcb, prog)
            elapsed = time.time() - t0
            rate    = (done[0] * batch_size) / max(elapsed, 1e-6)
            eta     = (len(chunks) - done[0]) * batch_size / max(rate, 1)
            _log(lcb, f"[Insane] Chunk {done[0]}/{len(chunks)}  ETA {eta:.1f}s")

            if frame_cb is not None and src_rgb is not None:
                with lock:
                    partial_indices[lo:hi] = all_matches[lo:hi, 0]
                _emit_frame(frame_cb, src_rgb[partial_indices], img_w, img_h)

    _log(lcb, f"[Insane] Queries done in {time.time()-t0:.2f}s")
    _cb(pcb, 0.72)

    _log(lcb, "[Insane] De-duplicating…")
    result, available = _dedup_vectorised(all_matches, N, K, pcb, 0.72, 0.94, lcb)

    unresolved = np.where(result == -1)[0]
    if len(unresolved):
        unused = np.where(available)[0]
        assign = unused[np.arange(len(unresolved)) % max(len(unused), 1)]
        result[unresolved] = assign
        available[assign]  = False
        _log(lcb, f"[Insane] Fallback resolved {len(unresolved):,} px")

    _cb(pcb, 0.97)
    return result


# ─────────────────────────────────────────────────────────────
# PATCH
# ─────────────────────────────────────────────────────────────

def _patch(src_flat, tgt_flat, src_rgb, img_w, img_h,
           patch_size, batch_size, pcb, lcb, frame_cb=None) -> np.ndarray:
    N  = len(tgt_flat)
    ps = patch_size

    if img_w == 0 or img_h == 0:
        _log(lcb, "[Patch] img_w/img_h not provided — falling back to balanced.")
        return _balanced(src_flat, tgt_flat, batch_size, pcb, lcb, frame_cb, src_rgb, img_w, img_h)

    _log(lcb, f"[Patch] {img_w}×{img_h} image, patch={ps}×{ps}")
    _cb(pcb, 0.05)

    src_grid = src_flat.reshape(img_h, img_w, 3)
    tgt_grid = tgt_flat.reshape(img_h, img_w, 3)

    result    = np.full(N, -1, dtype=np.int64)
    available = np.ones(N, dtype=bool)

    src_patch_means = []
    tgt_patch_means = []
    src_patch_idxs  = []
    tgt_patch_idxs  = []

    for row in range(0, img_h - ps + 1, ps):
        for col in range(0, img_w - ps + 1, ps):
            r_end = min(row + ps, img_h)
            c_end = min(col + ps, img_w)
            flat_idx = []
            for r in range(row, r_end):
                for c in range(col, c_end):
                    flat_idx.append(r * img_w + c)
            arr = np.array(flat_idx, dtype=np.int64)
            src_patch_means.append(src_grid[row:r_end, col:c_end].mean(axis=(0, 1)))
            tgt_patch_means.append(tgt_grid[row:r_end, col:c_end].mean(axis=(0, 1)))
            src_patch_idxs.append(arr)
            tgt_patch_idxs.append(arr)

    if not src_patch_means:
        _log(lcb, "[Patch] No full patches — falling back to balanced.")
        return _balanced(src_flat, tgt_flat, batch_size, pcb, lcb, frame_cb, src_rgb, img_w, img_h)

    src_means_arr = np.array(src_patch_means, dtype=np.float32)
    tgt_means_arr = np.array(tgt_patch_means, dtype=np.float32)
    P             = len(src_means_arr)

    patch_tree     = cKDTree(src_means_arr)
    src_patch_used = np.zeros(P, dtype=bool)

    K_patch = min(16, P)
    _, patch_matches = patch_tree.query(tgt_means_arr, k=K_patch)
    patch_matches    = np.atleast_2d(patch_matches)

    matched_src_patches = np.full(P, -1, dtype=np.int64)

    for t_idx in range(P):
        for col in range(K_patch):
            s_idx = int(patch_matches[t_idx, col])
            if not src_patch_used[s_idx]:
                matched_src_patches[t_idx] = s_idx
                src_patch_used[s_idx]      = True
                break
        _cb(pcb, 0.05 + 0.55 * (t_idx + 1) / P)

    _log(lcb, "[Patch] Patch assignments done. Filling pixel indices…")
    _cb(pcb, 0.62)

    for t_idx in range(P):
        s_idx = matched_src_patches[t_idx]
        if s_idx < 0:
            continue
        s_px  = src_patch_idxs[s_idx]
        t_px  = tgt_patch_idxs[t_idx]
        s_lum = src_flat[s_px, 0]
        t_lum = tgt_flat[t_px, 0]
        s_sorted = s_px[np.argsort(s_lum)]
        t_sorted = t_px[np.argsort(t_lum)]
        for t_p, s_p in zip(t_sorted, s_sorted):
            if result[t_p] == -1 and available[s_p]:
                result[t_p]    = s_p
                available[s_p] = False

        # Emit frame every 10% of patches
        if frame_cb is not None and (t_idx + 1) % max(1, P // 10) == 0:
            partial = result.copy()
            # Fill unassigned slots with source identity
            unassigned = partial == -1
            partial[unassigned] = np.where(unassigned)[0] % N
            _emit_frame(frame_cb, src_rgb[partial], img_w, img_h)

    _cb(pcb, 0.82)

    unmatched_tgt = np.where(result == -1)[0]
    unused_src    = np.where(available)[0]
    if len(unmatched_tgt) > 0 and len(unused_src) > 0:
        _log(lcb, f"[Patch] Fallback for {len(unmatched_tgt):,} unmatched pixels…")
        um_lum = tgt_flat[unmatched_tgt, 0]
        un_lum = src_flat[unused_src, 0]
        um_ord = unmatched_tgt[np.argsort(um_lum)]
        un_ord = unused_src[np.argsort(un_lum)]
        mn     = min(len(um_ord), len(un_ord))
        result[um_ord[:mn]]     = un_ord[:mn]
        available[un_ord[:mn]]  = False

    still_unresolved = np.where(result == -1)[0]
    still_unused     = np.where(available)[0]
    if len(still_unresolved) and len(still_unused):
        assign = still_unused[:len(still_unresolved)]
        result[still_unresolved[:len(assign)]] = assign
        available[assign] = False

    _cb(pcb, 0.97)
    return result


# ─────────────────────────────────────────────────────────────
# Shared dedup
# ─────────────────────────────────────────────────────────────

def _dedup_vectorised(all_matches, N, K, pcb, p_start, p_end, lcb):
    result    = np.full(N, -1, dtype=np.int64)
    available = np.ones(N, dtype=bool)
    for col in range(K):
        cands   = all_matches[:, col]
        need    = result == -1
        can     = need & available[cands]
        result[can]           = cands[can]
        available[cands[can]] = False
        _cb(pcb, p_start + (p_end - p_start) * (col + 1) / K)
        if not need.any():
            _log(lcb, f"[Dedup] All assigned after {col+1} columns.")
            break
    return result, available


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _cb(fn, v):
    if fn: fn(float(np.clip(v, 0, 1)))

def _log(fn, msg):
    if fn: fn(str(msg))
