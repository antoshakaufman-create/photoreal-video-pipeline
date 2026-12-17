#!/usr/bin/env python3
"""Measure temporal std on a specific crop (src + tgt)."""
from __future__ import annotations
import subprocess
import sys
import numpy as np


def measure(path, ss, x, y, w=256, h=144, dur=2.0):
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(ss), "-t", str(dur),
         "-i", path, "-vf", f"format=gray,crop={w}:{h}:{x}:{y}",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True)
    n = len(r.stdout) // (w * h)
    if n < 8:
        return None, None, n
    a = np.frombuffer(r.stdout[:n * w * h],
                      dtype=np.uint8).reshape(n, h, w).astype(np.float32)
    tstd = a.std(0)
    tone = a.mean(0).mean()
    return float(tstd.mean()), float(tone), n


if __name__ == "__main__":
    src, tgt = sys.argv[1], sys.argv[2]
    src_ss, tgt_ss = float(sys.argv[3]), float(sys.argv[4])
    x, y = int(sys.argv[5]), int(sys.argv[6])
    w = int(sys.argv[7]) if len(sys.argv) > 7 else 256
    h = int(sys.argv[8]) if len(sys.argv) > 8 else 144

    sx, tone_sx, n1 = measure(src, src_ss, x, y, w, h)
    tx, tone_tx, n2 = measure(tgt, tgt_ss, x, y, w, h)

    if sx is None or tx is None:
        print(f"FAIL: frames src={n1} tgt={n2}")
        sys.exit(1)

    print(f"crop=({x},{y}) {w}x{h}  "
          f"src tone={tone_sx:.0f} src_std={sx:.2f}  "
          f"tgt tone={tone_tx:.0f} tgt_std={tx:.2f}  "
          f"diff={tx-sx:.2f}")