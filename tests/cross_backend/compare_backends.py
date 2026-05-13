"""Cross-backend pixel-diff harness for DomeLens OFX.

Plugin-agnostic: works for both DomeLens Fisheye and DomeLens Sphere
(v1.2.0+). Render each effect to a separate output directory.

Workflow (manual, per effect):
1. In Resolve, drop the DomeLens effect (Fisheye OR Sphere) on a test clip
   with known params.
2. Set Preferences > Memory and GPU > GPU processing mode = CUDA.
   Render a single frame to <out>/cuda.png.
3. Switch to OpenCL, render to <out>/opencl.png.
4. Disable GPU (CPU only), render to <out>/cpu.png.
5. Run this script:
     python compare_backends.py --dir <out>

It prints max channel diff per pair and fails if any pair exceeds the
tolerance threshold (default 2/255, per spec section 8.2).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError:
    sys.stderr.write("This script requires numpy and Pillow:\n  pip install numpy pillow\n")
    sys.exit(2)

TOLERANCE = 2.0 / 255.0  # spec section 8.2


def load_float(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGBA")
    return np.asarray(img, dtype=np.float32) / 255.0


def diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = np.abs(a - b)
    return float(d.max()), float(d.mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path,
                    help="Directory containing cuda.png, opencl.png, cpu.png")
    ap.add_argument("--tol", default=TOLERANCE, type=float,
                    help=f"Max-channel tolerance, default {TOLERANCE:.4f} (2/255)")
    args = ap.parse_args()

    paths = {name: args.dir / f"{name}.png" for name in ("cuda", "opencl", "cpu")}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        sys.stderr.write("Missing frames:\n  " + "\n  ".join(missing) + "\n")
        return 2

    imgs = {name: load_float(p) for name, p in paths.items()}
    shapes = {name: img.shape for name, img in imgs.items()}
    if len(set(shapes.values())) != 1:
        sys.stderr.write(f"Frame shapes differ: {shapes}\n")
        return 2

    failed = False
    for a, b in [("cuda", "cpu"), ("opencl", "cpu"), ("cuda", "opencl")]:
        mx, mean = diff(imgs[a], imgs[b])
        verdict = "OK" if mx <= args.tol else "FAIL"
        if mx > args.tol:
            failed = True
        print(f"[{verdict}] {a:>6} vs {b:>6}  max={mx:.4f}  mean={mean:.6f}  "
              f"({mx*255:.2f}/255 vs tol {args.tol*255:.2f}/255)")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
