#!/usr/bin/env python3
"""
Grain measurement via subtraction isolation.

Isolates the finish-stage grain by subtracting the base-only render
(scale + deband + cas0.35 + vignette) from the full render
(base + cas0.15 + grain + lut-mask + merge). What remains is the grain
signal plus the small cas0.15 sharpening residue.

Reports sigma8 (mean per-8x8-block standard deviation) restricted to
midtone luminance (90-180) and to highlights (200-240).
"""
import subprocess
import sys
import numpy as np


def decode_raw(path: str, width: int, height: int) -> np.ndarray:
    """Decode an image to a raw RGB float array of shape (height, width, 3)."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    expected = width * height * 3
    if len(raw) != expected:
        raise ValueError(f"{path}: expected {expected} bytes, got {len(raw)}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).astype(np.float32)


def sigma8(diff: np.ndarray, luma_mask: np.ndarray) -> float:
    """
    Mean standard deviation over 8x8 blocks of the per-pixel difference,
    counting only blocks whose luma mask coverage is above 50%.

    The grain is applied to the Y plane, so a colour difference is collapsed
    to a single channel before the block statistics are taken.
    """
    if diff.ndim == 3:
        diff = diff.mean(axis=2)
    h, w = diff.shape
    bh, bw = h // 8, w // 8
    trimmed = diff[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
    mask_trimmed = luma_mask[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
    covered = mask_trimmed.reshape(bh, bw, -1).mean(axis=2) > 0.5
    if not covered.any():
        return float("nan")
    block_std = trimmed.reshape(bh, bw, -1).std(axis=2)
    return float(block_std[covered].mean())


def main() -> int:
    if len(sys.argv) != 5:
        print("usage: measure_grain.py <src> <base_only> <out> <WxH>", file=sys.stderr)
        return 2
    src_path, base_path, out_path, size = sys.argv[1:5]
    width, height = (int(v) for v in size.lower().split("x"))

    src = decode_raw(src_path, width, height)
    base = decode_raw(base_path, width, height)
    out = decode_raw(out_path, width, height)

    diff = out - base
    luma = out.mean(axis=2)

    midtones = (luma >= 90) & (luma <= 180)
    highlights = (luma >= 200) & (luma <= 240)

    print(f"=== {out_path} @ {width}x{height} ===")
    print(f"  midtone coverage    : {midtones.mean() * 100:.1f}%")
    print(f"  highlight coverage  : {highlights.mean() * 100:.1f}%")
    print(f"  sigma8 (midtone)    : {sigma8(diff, midtones):.3f}")
    print(f"  sigma8 (highlight)  : {sigma8(diff, highlights):.3f}")
    print(f"  diff mean abs       : {np.abs(diff).mean():.3f}")
    print(f"  diff p99            : {np.percentile(np.abs(diff), 99):.3f}")

    mid_sigma = sigma8(diff, midtones)
    if 3.5 <= mid_sigma <= 5.0:
        print("  GATE: PASS (midtone sigma8 within 3.5-5.0)")
    else:
        print(f"  GATE: OUT OF RANGE (midtone sigma8 {mid_sigma:.3f}, target 3.5-5.0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())