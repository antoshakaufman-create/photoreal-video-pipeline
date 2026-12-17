#!/usr/bin/env python3
"""
Smoke test for the Modal photoreal endpoint.

Two POSTs are made with the SAME seed:
  * finish=neutral -> full pipeline output
  * finish=none    -> refinement only (no grain stage)
Because the seed is pinned, the GPU stage is identical in both runs, so the
difference between the two images isolates the grain stage exactly (this is the
same isolation trick used by pipeline/measure_grain.py).

Usage:
    python3 test_leaf.py <endpoint_url> [image_path] [--denoise 0.35]
                         [--max-side 2048] [--seed 1111] [--token-file .photoreal_token]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGE = os.environ.get("TEST_IMAGE", os.path.join(HERE, "..", "input", "test.png"))
DEFAULT_OUT = os.path.join(HERE, "..", "work", "leaf_modal_result.png")


def decode_raw(path: str, width: int, height: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        capture_output=True,
        check=True,
    ).stdout
    expected = width * height * 3
    if len(raw) != expected:
        raise ValueError(f"{path}: got {len(raw)} bytes, expected {expected}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).astype(np.float32)


def sigma8(diff: np.ndarray, luma_mask: np.ndarray) -> float:
    """Mean per-8x8-block std of the per-pixel difference over masked blocks."""
    if diff.ndim == 3:
        diff = diff.mean(axis=2)
    h, w = diff.shape
    bh, bw = h // 8, w // 8
    if bh == 0 or bw == 0:
        return float("nan")
    trimmed = diff[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
    mask_t = luma_mask[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
    covered = mask_t.reshape(bh, bw, -1).mean(axis=2) > 0.5
    if not covered.any():
        return float("nan")
    return float(trimmed.reshape(bh, bw, -1).std(axis=2)[covered].mean())


def spectral_slope(gray: np.ndarray, crop: int = 512) -> float:
    """log-log slope of the radial power spectrum (natural photos: -2.5..-3.2)."""
    h, w = gray.shape
    y0, x0 = max(0, h // 2 - crop // 2), max(0, w // 2 - crop // 2)
    patch = gray[y0 : y0 + crop, x0 : x0 + crop].astype(np.float64)
    ph, pw = patch.shape
    power = np.abs(np.fft.fftshift(np.fft.fft2(patch - patch.mean()))) ** 2
    yy, xx = np.mgrid[0:ph, 0:pw]
    radius = np.sqrt((yy - ph // 2) ** 2 + (xx - pw // 2) ** 2).astype(int)
    rmax = min(ph, pw) // 2
    ks = np.arange(8, rmax)
    prof = np.array([power[radius == k].mean() for k in ks])
    return float(np.polyfit(np.log(ks), np.log(prof + 1e-9), 1)[0])


def region_stats(img: np.ndarray, gray: np.ndarray) -> dict:
    return {
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "white_max": float(gray.max()),
        "clip_pct": float((gray >= 255).mean() * 100.0),
        "black_pct": float((gray <= 5).mean() * 100.0),
    }


def post_image(url: str, token: str, data: bytes, **params) -> tuple[bytes, float]:
    query = {"token": token, **{k: v for k, v in params.items() if v is not None}}
    started = time.time()
    response = requests.post(
        url,
        params=query,
        data=data,
        headers={"Content-Type": "application/octet-stream"},
        timeout=900,
    )
    elapsed = time.time() - started
    if response.status_code != 200:
        raise RuntimeError(
            f"HTTP {response.status_code}: {response.text[:500]}"
        )
    return response.content, elapsed


def build_side_by_side(original_path: str, result_path: str, out_path: str,
                       crop_w: int = 640, crop_h: int = 480) -> str:
    """Centre-crop of the original vs the result, upscaled 2x, side by side."""
    from PIL import Image, ImageDraw

    left = Image.open(original_path).convert("RGB")
    right = Image.open(result_path).convert("RGB")
    if right.size != left.size:
        right = right.resize(left.size, Image.LANCZOS)
    width, height = left.size
    x0 = max(0, width // 2 - crop_w // 2)
    y0 = max(0, height // 2 - crop_h // 2)
    box = (x0, y0, min(width, x0 + crop_w), min(height, y0 + crop_h))
    lc, rc = left.crop(box), right.crop(box)
    scale = 2
    lc = lc.resize((lc.width * scale, lc.height * scale), Image.NEAREST)
    rc = rc.resize((rc.width * scale, rc.height * scale), Image.NEAREST)
    canvas = Image.new("RGB", (lc.width + rc.width + 12, lc.height + 34), (16, 16, 16))
    canvas.paste(lc, (0, 34))
    canvas.paste(rc, (lc.width + 12, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 10), "ORIGINAL (AI)", fill=(255, 190, 120))
    draw.text((lc.width + 20, 10), "MODAL PIPELINE", fill=(140, 255, 160))
    canvas.save(out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", help="Modal endpoint URL")
    parser.add_argument("image", nargs="?", default=DEFAULT_IMAGE)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--denoise", type=float, default=0.35)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--tile", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--max-side", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--token-file", default=os.path.join(HERE, ".photoreal_token"))
    args = parser.parse_args()

    with open(args.token_file) as handle:
        token = handle.read().strip()
    with open(args.image, "rb") as handle:
        source_bytes = handle.read()

    common = dict(
        denoise=args.denoise, steps=args.steps, tile=args.tile, overlap=args.overlap,
        guidance=args.guidance, max_side=args.max_side, seed=args.seed,
    )

    print(f"[1/2] POST finish=neutral  ({len(source_bytes)/1e6:.1f} MB source)")
    full_bytes, full_secs = post_image(args.url, token, source_bytes, finish="neutral", **common)
    with open(args.out, "wb") as handle:
        handle.write(full_bytes)
    print(f"      -> {args.out}  {len(full_bytes)/1e6:.2f} MB in {full_secs:.1f}s")

    print("[2/2] POST finish=none     (same seed -> isolates the grain stage)")
    base_bytes, base_secs = post_image(args.url, token, source_bytes, finish="none", **common)
    base_path = "/tmp/leaf_modal_base.png"
    with open(base_path, "wb") as handle:
        handle.write(base_bytes)
    print(f"      -> {base_path}  {len(base_bytes)/1e6:.2f} MB in {base_secs:.1f}s")

    # ---- metrics ----
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", args.out],
        capture_output=True, check=True, text=True,
    ).stdout
    stream = json.loads(probe)["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])

    orig = decode_raw(args.image, width, height)
    full = decode_raw(args.out, width, height)
    base = decode_raw(base_path, width, height)

    orig_gray, full_gray, base_gray = orig.mean(2), full.mean(2), base.mean(2)
    diff = full - base
    luma = full_gray
    midtones = (luma >= 90) & (luma <= 180)
    highlights = (luma >= 200) & (luma <= 240)

    grain_mid = sigma8(diff, midtones)
    grain_hi = sigma8(diff, highlights)

    print("\n" + "=" * 70)
    print(f"RESULT  {width}x{height}   render {full_secs:.1f}s (incl. cold start)")
    print("=" * 70)
    print(f"{'metric':<26}{'source':>12}{'refined':>12}{'finished':>12}")
    so = region_stats(orig, orig_gray)
    sr = region_stats(full, full_gray)
    sf = region_stats(base, base_gray)
    for key, label in (("mean", "mean luma"), ("std", "contrast (luma std)"),
                       ("white_max", "white point"), ("clip_pct", "clipped >=255 %"),
                       ("black_pct", "crushed <=5 %")):
        print(f"{label:<26}{so[key]:>12.2f}{sr[key]:>12.2f}{sf[key]:>12.2f}")
    slope_o = spectral_slope(orig_gray)
    slope_r = spectral_slope(full_gray)
    print(f"{'spectral slope':<26}{slope_o:>12.3f}{slope_r:>12.3f}")
    print("  (natural photos: -2.5..-3.2 ; closer to that = more micro-texture)")
    print(f"\ngrain sigma8 midtone   : {grain_mid:.3f}   (gate 3.5-5.0 -> "
          f"{'PASS' if 3.5 <= grain_mid <= 5.0 else 'OUT OF RANGE'})")
    print(f"grain sigma8 highlight : {grain_hi:.3f}")
    print(f"grain bias (mean abs)  : {np.abs(diff).mean():.3f}   (want ~0: no level shift)")

    cmp_path = build_side_by_side(args.image, args.out,
                                  os.path.join(HERE, "..", "work", "leaf_modal_zoomcmp.png"))
    print(f"\nside-by-side zoom -> {cmp_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())