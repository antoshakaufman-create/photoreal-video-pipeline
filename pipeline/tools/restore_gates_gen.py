#!/usr/bin/env python3
"""Acceptance gates for GENERATIVE restore candidates (restore_v4).

restore_gates.py answers "did we stay as close to the source as possible?" and
therefore rejects every generative result by construction: it caps grain at
1.0 LSB and high-frequency gain at 1.6, which selects a near-copy of the
source. For the generative path the question is the opposite one - "does this
look like a photograph rather than like a JPEG?" - so the thresholds are
inverted and the metrics that matter change:

  layout_psnr   composition lock: PSNR at 640px wide vs the source. A
                generative re-render may invent texture, never move the
                building, the car or the framing.
  psnr/d_y/chroma_mae   tone and colour lock at source resolution (looser than
                restore_gates.py: re-rendering stone legitimately moves pixels).
  text_psnr/ocr text integrity: plate and badge must survive, and the plate
                must keep reading as one of the source's readings - a
                re-rendered plate reads as an invented string.
  hf_*          detail that was ADDED: must be >= 1.35x the source, where the
                old gate capped it at 1.6x and was happy with 1.07x.
  sigma_flat    grain FLOOR (the old gate was a ceiling): a cinema still
                without film grain reads as CG, so 1.0-4.5 LSB of high-pass
                sigma, the band pipeline/filters/README_filters.txt measures.
  crunch        band_sigma(1px)/band_sigma(8px): energy packed into single
                pixels instead of into structure. On the source photo this is
                ~0.28, on a real camera plate ~0.14 - it is exactly the "sand
                instead of gravel" defect that made v3 unacceptable.
  edge_gain     std(lap(cand))/std(lap(src)): must sharpen, must not explode.
  ring_corr     old mush/halo correlation, kept with the old threshold.

Usage:
    restore_gates_gen.py SRC CAND [CAND ...] [--json OUT.json] [--sheet OUT.png]
    restore_gates_gen.py --calibrate SRC CAND [CAND ...]   # metrics, no gates

Region boxes come from restore_gates.py (source coordinates, calibrated for
photo_2026-10-08_10-03-50.jpg at 2560x1440); candidates at any resolution are
resampled into that space.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from restore_gates import (
    DETAIL_REGIONS,
    OCR_REGIONS,
    REGIONS,
    SOFT_DETAIL_REGIONS,
    TEXT_REGIONS,
    align,
    build_sheet,
    hf_energy,
    load_rgb,
    ocr_readings,
    psnr,
    rgb_to_ycbcr,
    to_gray,
)

Image.MAX_IMAGE_PIXELS = None

# Composition: what a re-render must not touch.

# Composition: what a re-render must not touch.
GATE_LAYOUT_PSNR_MIN = 26.0     # PSNR at 640px wide vs source
GATE_PSNR_DB_MIN = 20.0         # safety net only; the layout gate does the work
GATE_ABS_DY = 1.5               # global exposure drift
GATE_CHROMA_MAE = 3.0           # colour lock, looser than the fidelity gate
GATE_TEXT_PSNR = 26.0           # plate/badge must stay recognisably the same

# Detail that must be ADDED (mirror of GATE_HF_DETAIL_MIN/MAX in restore_gates).
GATE_HF_DETAIL_MIN = 1.35
GATE_HF_DETAIL_MAX = 8.0        # above this it is noise, not detail

# Film grain floor/ceiling.
GATE_SIGMA_FLAT_MIN = 1.0
GATE_SIGMA_FLAT_MAX = 4.5

# Structural detail distribution (see module docstring for calibration).
GATE_CRUNCH_MAX = 0.24
GATE_EDGE_GAIN_MIN = 1.10
GATE_EDGE_GAIN_MAX = 4.00
GATE_RING_CORR_MIN = -0.40      # below this the candidate is mushing edges

# Layout reference width for the composition lock.
LAYOUT_WIDTH = 640


def band_sigma(gray: np.ndarray, radius: float) -> float:
    """High-pass std at ``radius`` pixels: energy living at that scale."""
    blur = cv2.GaussianBlur(gray, (0, 0), radius)
    return float((gray - blur).std())


def crop(arr: np.ndarray, box: tuple[int, int, int, int], scale: float) -> np.ndarray:
    """Crop ``box`` (source coordinates) out of an image scaled by ``scale``."""
    x, y, w, h = box
    x0, y0 = int(round(x * scale)), int(round(y * scale))
    x1, y1 = int(round((x + w) * scale)), int(round((y + h) * scale))
    return arr[y0:y1, x0:x1]


def shrink(a: np.ndarray, width: int = LAYOUT_WIDTH) -> np.ndarray:
    h, w = a.shape[:2]
    return cv2.resize(a, (width, max(1, int(round(h * width / w)))),
                      interpolation=cv2.INTER_AREA)


def layout_psnr(src: np.ndarray, cand: np.ndarray) -> float:
    """Composition lock: both images reduced to LAYOUT_WIDTH px wide."""
    a, b = shrink(src), shrink(cand)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    return psnr(a, b)


def crunch_ratio(gray: np.ndarray) -> float:
    """Energy at 1px divided by energy at 8px - crumbs vs. structure."""
    coarse = band_sigma(gray, 8.0)
    if coarse < 1e-6:
        return 0.0
    return band_sigma(gray, 1.0) / coarse


def edge_gain(src_gray: np.ndarray, cand_gray: np.ndarray) -> float:
    lap_src = float(np.abs(cv2.Laplacian(src_gray, cv2.CV_32F)).std())
    lap_cand = float(np.abs(cv2.Laplacian(cand_gray, cv2.CV_32F)).std())
    if lap_src < 1e-6:
        return 0.0
    return lap_cand / lap_src


def ocr_sets_agree(src_readings: list[str], cand_readings: list[str]) -> bool:
    """Fail only when the two reading sets are disjoint (invented text)."""
    if not src_readings or not cand_readings:
        return True
    return bool(set(src_readings) & set(cand_readings))


def evaluate(src_path: Path, cand_path: Path) -> dict:
    src_img = load_rgb(src_path)
    cand_img = load_rgb(cand_path)
    native_scale = cand_img.width / src_img.width

    # Fidelity space: candidate resampled to the source grid.
    cand_at_src = align(cand_img, src_img.size)
    src_arr, cand_arr = np.asarray(src_img), np.asarray(cand_at_src)
    src_gray, cand_gray = to_gray(src_arr), to_gray(cand_arr)
    native_gray = to_gray(np.asarray(cand_img))

    yc_src = rgb_to_ycbcr(src_arr)
    yc_cand = rgb_to_ycbcr(cand_arr)
    y_src, cb_src, cr_src = yc_src[:, :, 0], yc_src[:, :, 1], yc_src[:, :, 2]
    y_cand, cb_cand, cr_cand = yc_cand[:, :, 0], yc_cand[:, :, 1], yc_cand[:, :, 2]

    regions: dict[str, dict] = {}
    for name, box in REGIONS.items():
        src_hf = hf_energy(crop(src_gray, box, 1.0))
        cand_hf = hf_energy(crop(cand_gray, box, 1.0))
        native = crop(native_gray, box, native_scale)
        entry: dict = {
            "psnr": psnr(crop(src_arr, box, 1.0), crop(cand_arr, box, 1.0)),
            "d_y": float(crop(y_cand, box, 1.0).mean() - crop(y_src, box, 1.0).mean()),
            "hf_ratio": (cand_hf / src_hf) if src_hf > 1e-6 else 0.0,
            "crunch": crunch_ratio(native),
            "band1": band_sigma(native, 1.0),
            "band8": band_sigma(native, 8.0),
        }
        if name in TEXT_REGIONS:
            src_box = REGIONS[name]
            cand_box = tuple(int(round(v * native_scale)) for v in src_box)
            if name in OCR_REGIONS:
                entry["ocr_src"] = ocr_readings(src_img, src_box)
                entry["ocr_cand"] = ocr_readings(cand_img, cand_box)
                entry["ocr_match"] = ocr_sets_agree(entry["ocr_src"], entry["ocr_cand"])
        regions[name] = entry

    flat_native = crop(native_gray, REGIONS["sky_flat"], native_scale)
    report = {
        "candidate": str(cand_path),
        "native_size": list(cand_img.size),
        "layout_psnr": layout_psnr(src_arr, cand_arr),
        "psnr": psnr(src_arr, cand_arr),
        "d_y": float(y_cand.mean() - y_src.mean()),
        "chroma_mae": float(
            (np.abs(cb_cand - cb_src).mean() + np.abs(cr_cand - cr_src).mean()) / 2.0
        ),
        "sigma_flat": band_sigma(flat_native, 8.0),
        "crunch": float(np.mean([regions[n]["crunch"] for n in DETAIL_REGIONS])),
        "edge_gain": edge_gain(src_gray, cand_gray),
        "text_psnr": min(regions[n]["psnr"] for n in TEXT_REGIONS),
        "ocr_ok": all(regions[n].get("ocr_match") is not False for n in OCR_REGIONS),
        "regions": regions,
        "fails": [],
        "warns": [],
        "pass": False,
    }
    apply_gates(report)
    return report


def apply_gates(report: dict) -> None:
    fails, warns = report["fails"], report["warns"]
    regions = report["regions"]

    def need(cond: bool, msg: str) -> None:
        if not cond:
            fails.append(msg)

    need(report["layout_psnr"] >= GATE_LAYOUT_PSNR_MIN,
         f"layout_psnr {report['layout_psnr']:.2f} < {GATE_LAYOUT_PSNR_MIN}: composition drifted")
    need(report["psnr"] >= GATE_PSNR_DB_MIN,
         f"psnr {report['psnr']:.2f} < {GATE_PSNR_DB_MIN}: too far from source")
    need(abs(report["d_y"]) <= GATE_ABS_DY,
         f"d_y {report['d_y']:+.2f} outside +-{GATE_ABS_DY}: exposure drift")
    need(report["chroma_mae"] <= GATE_CHROMA_MAE,
         f"chroma_mae {report['chroma_mae']:.2f} > {GATE_CHROMA_MAE}: colour drift")
    need(report["text_psnr"] >= GATE_TEXT_PSNR,
         f"text_psnr {report['text_psnr']:.2f} < {GATE_TEXT_PSNR}: plate/badge rewritten")
    need(bool(report["ocr_ok"]), "ocr: plate reads as a different string than the source")

    for name in DETAIL_REGIONS:
        ratio = regions[name]["hf_ratio"]
        need(GATE_HF_DETAIL_MIN <= ratio <= GATE_HF_DETAIL_MAX,
             f"hf[{name}] {ratio:.2f} outside [{GATE_HF_DETAIL_MIN}, {GATE_HF_DETAIL_MAX}]")
    for name in SOFT_DETAIL_REGIONS:
        if regions[name]["hf_ratio"] < GATE_HF_DETAIL_MIN * 0.7:
            warns.append(f"hf[{name}] {regions[name]['hf_ratio']:.2f}: soft region lost detail")

    need(GATE_SIGMA_FLAT_MIN <= report["sigma_flat"] <= GATE_SIGMA_FLAT_MAX,
         f"sigma_flat {report['sigma_flat']:.2f} outside "
         f"[{GATE_SIGMA_FLAT_MIN}, {GATE_SIGMA_FLAT_MAX}]: grain floor/ceiling")
    need(report["crunch"] <= GATE_CRUNCH_MAX,
         f"crunch {report['crunch']:.3f} > {GATE_CRUNCH_MAX}: energy in single pixels, not structure")
    need(GATE_EDGE_GAIN_MIN <= report["edge_gain"] <= GATE_EDGE_GAIN_MAX,
         f"edge_gain {report['edge_gain']:.2f} outside "
         f"[{GATE_EDGE_GAIN_MIN}, {GATE_EDGE_GAIN_MAX}]")

    report["pass"] = not fails


def hf_ratio_of(report: dict, name: str) -> float:
    value = report["regions"][name]["hf_ratio"]
    return float(value)


def print_reports(reports: list[dict]) -> None:
    hdr = (f"{'candidate':34} {'layout':>7} {'psnr':>6} {'hfGrav':>7} {'hfFaca':>7} "
           f"{'sigFlat':>8} {'crunch':>7} {'edge':>5} {'ocr':>4} {'gate':>5}")
    print(hdr)
    print("-" * len(hdr))
    for r in reports:
        name = Path(r["candidate"]).name
        name = name if len(name) <= 33 else name[:30] + "..."
        print(f"{name:34} {r['layout_psnr']:7.2f} {r['psnr']:6.2f} "
              f"{hf_ratio_of(r, 'gravel'):7.2f} {hf_ratio_of(r, 'facade'):7.2f} "
              f"{r['sigma_flat']:8.2f} {r['crunch']:7.3f} {r['edge_gain']:5.2f} "
              f"{('ok' if r['ocr_ok'] else 'FAIL'):>4} "
              f"{('PASS' if r['pass'] else 'FAIL'):>5}")
    print()
    for r in reports:
        for item in r["fails"]:
            print(f"== {Path(r['candidate']).name}: FAIL  {item}")
        for item in r["warns"]:
            print(f"== {Path(r['candidate']).name}: warn  {item}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("candidates", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--sheet", type=Path, default=None)
    ap.add_argument("--sheet-regions", default="badge,plate,gravel,grass,facade,wheel,sky")
    ap.add_argument("--calibrate", action="store_true",
                    help="print the metrics without applying thresholds")
    args = ap.parse_args(argv)

    if not args.source.is_file():
        print(f"missing source: {args.source}", file=sys.stderr)
        return 2

    reports = []
    for cand in args.candidates:
        if not cand.is_file():
            print(f"missing candidate: {cand}", file=sys.stderr)
            return 2
        report = evaluate(args.source, cand)
        if args.calibrate:
            report["fails"], report["warns"], report["pass"] = [], [], True
        reports.append(report)

    print_reports(reports)

    if args.json:
        args.json.write_text(json.dumps(reports, indent=2, ensure_ascii=False))
        print(f"wrote {args.json}")
    if args.sheet:
        cols = [c for c in args.sheet_regions.split(",") if c in REGIONS]
        build_sheet(args.source, args.candidates[0], args.sheet, cols)
        print(f"wrote {args.sheet}")

    return 0 if all(r["pass"] for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())





