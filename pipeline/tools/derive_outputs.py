#!/usr/bin/env python3
"""Derive the delivery sizes from a native (model-scale) restoration.

The Modal endpoint returns the super-resolver's own output (x4 for every model
we run). Both deliverables and the gate measurement come from that single
artefact so nothing is resampled twice:

  <stem>_4k.png    3840x2160 (aspect-fitted)   -> what is delivered
  <stem>_src.png   source dimensions           -> what restore_gates.py scores

Usage:
    derive_outputs.py NATIVE.png [NATIVE2.png ...] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

BOX_4K = (3840, 2160)


def fit_box(width: int, height: int, box_w: int = 3840, box_h: int = 2160) -> tuple[int, int]:
    """Largest size with the input aspect that still fits inside the box."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    scale = min(box_w / width, box_h / height)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def luma_offset(probe: Image.Image, reference: Image.Image) -> float:
    """Rec.601 luma shift that lines ``probe`` up with ``reference``.

    The gate measures drift in Y, so the correction has to be measured in Y
    too: an equal shift of R, G and B moves Y by exactly that value (the
    weights sum to 1) while Cb/Cr stay put (they sum to 0), which makes this a
    pure exposure correction. A vignette is spatial, not constant, so it is not
    fixed by this and stays caught by the regional gates.
    """
    a = np.asarray(probe, dtype="float32")
    b = np.asarray(reference, dtype="float32")
    luma = lambda x: 0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2]
    return float(luma(b).mean() - luma(a).mean())


def apply_offset(img: Image.Image, delta: float) -> Image.Image:
    """Add ``delta`` to every channel, rounding instead of truncating.

    NumPy's float->uint8 cast truncates toward zero, which silently drops any
    correction below 1.0 - the whole point of this function - so round first.
    """
    if abs(delta) < 1e-4:
        return img
    arr = np.asarray(img, dtype="float32")
    np.rint(arr + delta, out=arr)
    np.clip(arr, 0.0, 255.0, out=arr)
    return Image.fromarray(arr.astype("uint8"), "RGB")


def derive(
    native: Path,
    src_size: tuple[int, int],
    out_dir: Path,
    reference: Image.Image | None,
    match_luma: bool,
) -> list[Path]:
    img = Image.open(native)
    img.load()
    img = img.convert("RGB")
    written: list[Path] = []

    outputs: list[tuple[Path, Image.Image]] = []
    target_4k = fit_box(*img.size, *BOX_4K)
    if target_4k != img.size:
        outputs.append((out_dir / f"{native.stem}_4k.png", img.resize(target_4k, Image.LANCZOS)))
    if src_size != img.size:
        outputs.append((out_dir / f"{native.stem}_src.png", img.resize(src_size, Image.LANCZOS)))

    delta = 0.0
    if match_luma and reference is not None:
        src_img = next(
            (im for path, im in outputs if path.name.endswith("_src.png")), None
        )
        probe = src_img if src_img is not None else img.resize(reference.size, Image.LANCZOS)
        delta = luma_offset(probe, reference)

    for path, out in outputs:
        out = apply_offset(out, delta)
        out.save(path, format="PNG")
        written.append(path)
    if written:
        print(f"{native.name}: luma offset {delta:+.3f}", flush=True)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("natives", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--src-size",
        default="2560x1440",
        help="source image size as WxH, used for the gate-sized output",
    )
    ap.add_argument(
        "--src",
        type=Path,
        default=None,
        help="reference source image; enables the global luma match",
    )
    ap.add_argument(
        "--no-luma-match",
        action="store_true",
        help="keep the model's own brightness even when --src is given",
    )
    args = ap.parse_args(argv)

    try:
        src_w, src_h = (int(v) for v in args.src_size.lower().split("x"))
    except ValueError:
        print(f"--src-size must look like 2560x1440, got {args.src_size!r}", file=sys.stderr)
        return 2

    reference: Image.Image | None = None
    if args.src is not None:
        if not args.src.is_file():
            print(f"missing reference: {args.src}", file=sys.stderr)
            return 2
        reference = Image.open(args.src)
        reference.load()
        reference = reference.convert("RGB")

    rc = 0
    for native in args.natives:
        if not native.is_file():
            print(f"missing: {native}", file=sys.stderr)
            rc = 2
            continue
        out_dir = args.out_dir or native.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        for written in derive(
            native,
            (src_w, src_h),
            out_dir,
            reference,
            match_luma=not args.no_luma_match,
        ):
            print(f"{written} {Image.open(written).size}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
