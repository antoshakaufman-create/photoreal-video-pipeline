#!/usr/bin/env python3
"""
Build the neutral-finish candidates and report both the photometric
fidelity (black/midtone/white preservation, contrast) and the grain
amplitude, so the grain strength can be tuned against the target gate.

Design notes
------------
The base stage emits yuv444p10le whose Y plane is FULL range (0..1023).
The production finish staged luma through format=gray10le, which expands
limited->full (measured gray = 1.1653*Y - 72.94) and therefore wrote an
inflated luma back into the Y plane. It also used a +64/-64 "sandwich"
whose top clamp is 1023, which clips every native value above 959.

The neutral design keeps the grain in the native Y plane and drops the
sandwich, so nothing but the noise itself perturbs the signal.
"""
import os
import subprocess
import sys

import numpy as np

HERE = "/tmp/bot_img_test"
SRC = os.environ.get("TUNE_SRC", "input/frame.png")
W, H = 800, 533
BASE = "[base]format=yuv444p10le,cas=strength=0.15,split=2[cA][cB];"
FALLOFF = "lut2=c0=x+(y-x)*(0.92-0.80*min(1\\,max(0\\,(x-700)/280)))"


def decode(path: str) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3).astype(np.float32)


def render(name: str, finish: str) -> np.ndarray:
    base_text = open(f"{HERE}/base.txt", encoding="utf-8").read().strip()
    graph = f"{HERE}/cand_{name}.txt"
    with open(graph, "w", encoding="utf-8") as handle:
        handle.write(base_text + ";" + finish.strip() + "\n")
    out = f"{HERE}/cand_{name}.png"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", SRC, "-filter_complex_script", graph,
         "-map", "[out]", "-frames:v", "1", "-pix_fmt", "rgb24", out],
        check=True,
    )
    return decode(out)


def sigma8(diff: np.ndarray, mask: np.ndarray) -> float:
    if diff.ndim == 3:
        diff = diff.mean(axis=2)
    bh, bw = H // 8, W // 8
    d = diff[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
    m = mask[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
    covered = m.reshape(bh, bw, -1).mean(axis=2) > 0.5
    std = d.reshape(bh, bw, -1).std(axis=2)
    return float(std[covered].mean()) if covered.any() else float("nan")


def report(name: str, out: np.ndarray, base: np.ndarray, src_luma: np.ndarray) -> dict:
    diff = out - base
    luma = out.mean(axis=2)
    rows = {
        "deep_black": (src_luma < 16),
        "near_black": (src_luma >= 16) & (src_luma < 40),
        "midtone": (src_luma >= 90) & (src_luma <= 180),
        "white": (src_luma > 240),
    }
    mid = sigma8(diff, (luma >= 90) & (luma <= 180))
    hi = sigma8(diff, (luma >= 200) & (luma <= 240))
    contrast = luma.std() / src_luma.std()
    print(f"--- {name} ---")
    for label, mask in rows.items():
        if mask.any():
            print(f"  {label:11s} {base[mask].mean():8.2f} -> {out[mask].mean():8.2f}  "
                  f"({out[mask].mean() - base[mask].mean():+7.2f})")
    print(f"  contrast    {contrast:.4f}")
    print(f"  sigma8 mid  {mid:.3f}    sigma8 high {hi:.3f}")
    return {"mid": mid, "hi": hi, "contrast": contrast}


def main() -> int:
    src = decode(SRC)
    base = decode(f"{HERE}/baseonly_A.png")
    src_luma = src.mean(axis=2)
    print(f"BASE: black={base[src_luma < 16].mean():.2f} "
          f"mid={base[(src_luma >= 90) & (src_luma <= 180)].mean():.2f} "
          f"white={base[src_luma > 240].mean():.2f}\n")

    candidates = {}
    for strength in (16, 20, 24, 28):
        candidates[f"neutral_s{strength}"] = (
            f"{BASE}[cA]noise=c0s={strength}:c0f=u:all_seed=1111[g2];[cB][g2]{FALLOFF}[out]"
        )
    for strength in (20, 24):
        candidates[f"neutral_nomask_s{strength}"] = (
            f"{BASE}[cA]noise=c0s={strength}:c0f=u:all_seed=1111[g2];"
            "[cB][g2]lut2=c0=y[out]"
        )

    for name, finish in candidates.items():
        out = render(name, finish)
        report(name, out, base, src_luma)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())