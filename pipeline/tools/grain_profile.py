#!/usr/bin/env python3
"""Temporal-noise (grain) profiler for Photoreal photoreal validation.

Usage: grain_profile.py <src> <tgt> <ss> [dur] [label]

Dumps N frames of source and target as 8-bit gray, masks the pixels that are
static in the source, then reports:
  * noise floor: temporal std over static pixels (source vs target)
  * grain-vs-tone profile: temporal std binned by source luma (exposes grain
    killed in shadows / clipped blacks / highlight taper)
  * auto-selected static mid-tone windows (avoids measuring camera motion)
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np

W, H = 1920, 1080
LUMA_BINS = ((0, 32), (32, 64), (64, 96), (96, 128),
             (128, 160), (160, 192), (192, 224), (224, 256))
WIN_W, WIN_H = 256, 144
STATIC_FLOOR = 1.0
STATIC_PCT = 25
MOTION_MAX = 1.2
TONE_MIN, TONE_MAX = 40.0, 210.0


def dump(path, ss, dur, pix="gray"):
    """Decode `dur` seconds from `ss` as raw planar frames."""
    cmd = ["ffmpeg", "-v", "error", "-ss", str(ss), "-t", str(dur), "-i", path,
           "-vf", f"format={pix}", "-f", "rawvideo", "-pix_fmt", pix, "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (W * H)
    if n < 8:
        raise SystemExit(f"not enough frames from {path} (got {n})")
    return np.frombuffer(raw[: n * W * H], dtype=np.uint8).reshape(n, H, W).astype(np.float32)


def find_windows(smean, sstd, count=3):
    """Pick static, mid-tone, well-separated 256x144 windows."""
    step = 64
    cands = []
    for y in range(0, H - WIN_H + 1, step):
        for x in range(0, W - WIN_W + 1, step):
            win_std = float(sstd[y:y + WIN_H, x:x + WIN_W].mean())
            tone = float(smean[y:y + WIN_H, x:x + WIN_W].mean())
            if win_std > MOTION_MAX or not TONE_MIN <= tone <= TONE_MAX:
                continue
            cands.append((win_std, x, y, tone))
    cands.sort()
    picked = []
    for _, x, y, tone in cands:
        if any(abs(x - px) <= 320 and abs(y - py) <= 200 for px, py, _ in picked):
            continue
        picked.append((x, y, tone))
        if len(picked) >= count:
            break
    return picked


def profile(src_path, tgt_path, ss, dur=2.0, label=None, tgt_ss=None):
    label = label or tgt_path.rsplit("/", 1)[-1]
    src = dump(src_path, ss, dur)
    tgt = dump(tgt_path, tgt_ss if tgt_ss is not None else ss, dur)
    n = min(len(src), len(tgt))
    src, tgt = src[:n], tgt[:n]

    smean, sstd = src.mean(0), src.std(0)
    tmean, tstd = tgt.mean(0), tgt.std(0)
    thr = max(STATIC_FLOOR, float(np.percentile(sstd, STATIC_PCT)))
    static = sstd < thr

    print(f"=== {label} (ss={ss} frames={n})")
    print(f"static mask: thr={thr:.2f} covers {static.mean() * 100:.1f}% of pixels")
    print(f"noise floor (static px): src={sstd[static].mean():.2f} "
          f"tgt={tstd[static].mean():.2f} | tgt/all={tstd.mean():.2f}")

    parts = []
    for lo, hi in LUMA_BINS:
        sel = static & (smean >= lo) & (smean < hi)
        if not sel.any():
            continue
        lift = tmean[sel].mean() - smean[sel].mean()
        parts.append(f"{lo:3d}-{hi:3d} n={int(sel.sum()):7d} "
                     f"tgt={tstd[sel].mean():5.2f} lift={lift:+5.2f}")
    print("grain vs tone: " + " | ".join(parts))

    for x, y, tone in find_windows(smean, sstd):
        win_s = sstd[y:y + WIN_H, x:x + WIN_W].mean()
        win_t = tstd[y:y + WIN_H, x:x + WIN_W].mean()
        print(f"window ({x:4d},{y:4d}) tone={tone:6.1f} "
              f"src={win_s:.2f} tgt={win_t:.2f}")
    return tstd[static].mean()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Temporal-noise profiler")
    ap.add_argument("src", help="source (orig) video path")
    ap.add_argument("tgt", help="target (processed) video path")
    ap.add_argument("ss", type=float, help="seek time in source (seconds)")
    ap.add_argument("dur", type=float, nargs="?", default=2.0, help="duration (default 2)")
    ap.add_argument("label", nargs="?", help="optional label")
    ap.add_argument("--tgt-ss", type=float, default=None,
                    help="separate seek for target (default = ss)")
    args = ap.parse_args()
    profile(args.src, args.tgt, args.ss, args.dur, args.label, tgt_ss=args.tgt_ss)