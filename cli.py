#!/usr/bin/env python3
"""
Pixortify — CLI Tool
====================
Usage:
  # Single pair
  python cli.py --src foto.jpg --tgt target.jpg --mode balanced --side 256

  # Batch mode (process all source against one target)
  python cli.py --batch --src-dir ./sources/ --tgt target.jpg --out ./results/

  # All options
  python cli.py --help
"""
from __future__ import annotations

import argparse
import sys
import os
import time
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.pipeline import run, Config, GPU_BACKEND
from core.matcher  import GPU_BACKEND


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif"}


# ─────────────────────────────────────────────────────────────
# Progress bar for terminal
# ─────────────────────────────────────────────────────────────

def _tqdm_bar(p: float, msg: str, width: int = 40):
    filled = int(p * width)
    bar    = "█" * filled + "░" * (width - filled)
    pct    = int(p * 100)
    print(f"\r  [{bar}] {pct:3d}%  {msg:<45}", end="", flush=True)


# ─────────────────────────────────────────────────────────────
# Single run
# ─────────────────────────────────────────────────────────────

def process_one(src: str, tgt: str, cfg: Config,
                out_path: str, verbose: bool = True) -> dict:
    logs = []

    def _log(msg: str):
        if verbose:
            print(f"  {msg}")
        logs.append(msg)

    def _prog(p: float, msg: str):
        if verbose:
            _tqdm_bar(p, msg)

    result = run(src, tgt, cfg,
                 progress_cb=_prog,
                 log_cb=_log)

    if verbose:
        print()  # newline after progress bar

    result.image.save(out_path)

    if verbose:
        W, H = result.image.size
        m    = result.metrics
        print(f"\n  ✅  Saved → {out_path}")
        print(f"  📐  Size    : {W}×{H}")
        print(f"  📊  MSE     : {m.get('mse','—')}")
        print(f"  📊  PSNR    : {m.get('psnr','—')} dB")
        print(f"  📊  SSIM    : {m.get('ssim','—')}")
        print(f"  ⏱   Time    : {result.elapsed:.2f}s")
        print(f"  🖥   GPU     : {result.gpu_used}")

    return {"path": out_path, "metrics": result.metrics, "elapsed": result.elapsed}


# ─────────────────────────────────────────────────────────────
# Batch run
# ─────────────────────────────────────────────────────────────

def process_batch(src_dir: str, tgt: str, out_dir: str,
                  cfg: Config, verbose: bool = True):
    src_files = [f for f in Path(src_dir).iterdir()
                 if f.suffix.lower() in IMG_EXTS]

    if not src_files:
        print(f"❌  No image files found in {src_dir}")
        sys.exit(1)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    print(f"\n  Batch: {len(src_files)} source images → {out_dir}\n")
    print(f"  {'='*60}")

    results = []
    for i, src_f in enumerate(src_files, 1):
        out_stem = f"prir_{src_f.stem}_x_{Path(tgt).stem}_{cfg.mode}"
        out_path = str(Path(out_dir) / f"{out_stem}.png")
        print(f"\n  [{i}/{len(src_files)}] {src_f.name}")
        try:
            r = process_one(str(src_f), tgt, cfg, out_path, verbose)
            results.append(r)
        except Exception as e:
            print(f"  ❌  Error: {e}")

    print(f"\n  {'='*60}")
    print(f"  Batch complete: {len(results)}/{len(src_files)} succeeded.")
    total_t = sum(r["elapsed"] for r in results)
    print(f"  Total time: {total_t:.1f}s")


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Pixortify CLI — Pixel Rearrangement Image Reconstruction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py --src a.jpg --tgt b.jpg
  python cli.py --src a.jpg --tgt b.jpg --mode insane --side 512
  python cli.py --batch --src-dir ./input/ --tgt target.jpg --out ./output/
        """,
    )

    # Input
    parser.add_argument("--src",      type=str, help="Source image path")
    parser.add_argument("--tgt",      type=str, required=True, help="Target image path")
    parser.add_argument("--out",      type=str, default=None,
                        help="Output path (single) or folder (batch)")

    # Batch
    parser.add_argument("--batch",    action="store_true", help="Batch mode")
    parser.add_argument("--src-dir",  type=str, default=None,
                        help="Directory of source images (batch mode)")

    # Config
    parser.add_argument("--mode",     type=str, default="balanced",
                        choices=["fast", "balanced", "insane", "patch"],
                        help="Matching mode (default: balanced)")
    parser.add_argument("--side",     type=int, default=256,
                        help="Max output side length (default: 256)")
    parser.add_argument("--cs",       type=str, default="LAB",
                        choices=["LAB", "RGB", "HSV"],
                        help="Colour space (default: LAB)")
    parser.add_argument("--threads",  type=int, default=4,
                        help="CPU threads (default: 4)")
    parser.add_argument("--patch",    type=int, default=8, choices=[8, 16],
                        help="Patch size for patch mode (default: 8)")
    parser.add_argument("--no-eval",  action="store_true",
                        help="Skip MSE/PSNR/SSIM evaluation")
    parser.add_argument("--quiet",    action="store_true",
                        help="Minimal output")

    args = parser.parse_args()

    cfg = Config(
        max_side    = args.side,
        color_space = args.cs,
        mode        = args.mode,
        n_threads   = args.threads,
        patch_size  = args.patch,
        run_eval    = not args.no_eval,
    )

    verbose = not args.quiet

    if verbose:
        print(f"\n  Pixortify CLI")
        print(f"  {'='*50}")
        print(f"  GPU      : {GPU_BACKEND}")
        print(f"  Mode     : {cfg.mode}")
        print(f"  Max side : {cfg.max_side}")
        print(f"  CS       : {cfg.color_space}")
        print(f"  Threads  : {cfg.n_threads}")

    if args.batch:
        if not args.src_dir:
            parser.error("--batch requires --src-dir")
        out_dir = args.out or "./prir_output"
        process_batch(args.src_dir, args.tgt, out_dir, cfg, verbose)

    else:
        if not args.src:
            parser.error("Single mode requires --src")

        tgt_stem = Path(args.tgt).stem
        src_stem = Path(args.src).stem
        out_path = args.out or f"prir_{src_stem}_x_{tgt_stem}_{args.mode}.png"

        if verbose:
            print(f"  Source   : {args.src}")
            print(f"  Target   : {args.tgt}")
            print(f"  Output   : {out_path}")
            print()

        process_one(args.src, args.tgt, cfg, out_path, verbose)


if __name__ == "__main__":
    main()
