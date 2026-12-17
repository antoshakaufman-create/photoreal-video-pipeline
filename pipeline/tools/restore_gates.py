#!/usr/bin/env python3
"""Fidelity gates for photoreal-restore candidates.

Compares one or more candidate images against the untouched source and reports
the numbers that decide whether a restoration is allowed to ship:

  psnr          fidelity to the source (RGB, dB)
  d_y           mean luma shift -> catches vignette / exposure drift
  chroma_mae    mean |CbCr| shift -> catches colour-lock drift
  hf_*          high-frequency energy per region -> catches grain and mush
  ring_corr     cosine similarity of (cand - src) with lap(src)
                > 0 = oversharpened, ~0 = neutral, < 0 = blurred
  ocr_*         text read from the plate / badge -> catches hallucination

Usage:
    restore_gates.py SRC CAND [CAND ...] [--json OUT.json] [--sheet OUT.png]

Region boxes are in source coordinates and calibrated for
photo_2026-10-08_10-03-50.jpg (2560x1440).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None

# name -> (x, y, w, h) in source pixels
REGIONS: dict[str, tuple[int, int, int, int]] = {
    "plate": (1155, 1048, 84, 26),
    "badge": (1150, 988, 170, 26),
    "sky": (1760, 50, 460, 250),
    # Star-free patch inside `sky`, chosen as the flattest window of the source
    # (mean |Laplacian| 0.46). Grain shows up here; star sharpening does not,
    # which is why the noise gate reads this region and not `sky`.
    "sky_flat": (1760, 220, 120, 80),
    "gravel": (600, 1200, 500, 200),
    "grass": (80, 1150, 400, 200),
    "facade": (300, 150, 500, 300),
    "wheel": (1480, 1020, 260, 220),
    "headline": (1200, 975, 240, 55),
}

# Added high-frequency energy here is a defect (grain), not detail. Gated on
# absolute sigma (see GATE_SIGMA_FLAT_MAX) rather than on an HF ratio.
NOISE_REGIONS = ("sky_flat",)
# High-frequency energy must not fall here (detail would turn to mush).
DETAIL_REGIONS = ("gravel", "grass", "facade", "wheel", "badge", "plate")
# `sky` holds the stars: a soft threshold only, since removing the source's
# JPEG dither legitimately lowers its high-frequency energy too.
SOFT_DETAIL_REGIONS = ("sky",)
# Regions carrying legible text: fidelity gate + OCR where tesseract can read.
TEXT_REGIONS = ("plate", "badge")
# Tesseract reads the plate but not the stylised badge letters, so only the
# plate participates in the strict string-equality gate.
OCR_REGIONS = ("plate",)
# OCR settings. The plate reads as ETE / ETB / ERE depending on segmentation, so
# the gate compares *sets* of readings: it fails only when the two sets are
# disjoint, which is exactly what a re-rendered plate looks like.
OCR_PSM = (7, 6, 13, 8, 11)
OCR_SCALES = (4, 8)

# Acceptance thresholds.
GATE_PSNR_DB = 32.0
GATE_TEXT_PSNR = 30.0        # plate/badge must not be re-rendered
GATE_ABS_DY = 0.5
GATE_REGION_DY = 1.0         # per-region luma drift: catches vignette/gradient
GATE_CHROMA_MAE = 1.0
# Grain is gated on *absolute* noise amplitude in the flat sky, not on an HF
# ratio: the source patch is essentially noiseless (sigma 0.25), so a ratio
# would trip on +0.1 while the real defect - the v1/v2 grain - sits at 4.8.
GATE_SIGMA_FLAT_MAX = 1.0    # LSB of high-pass std in a flat region
# The source still carries JPEG ringing, which *inflates* its HF energy, so a
# cleaner result may legitimately score a little below 1.0.
GATE_HF_DETAIL_MIN = 0.90     # ratio to source
GATE_HF_DETAIL_MAX = 1.60     # ratio to source
# ring_gain = <cand - src, lap(src)> / <lap(src), lap(src)>: how much of the
# source edge contrast the candidate re-adds. Unlike ring_corr it does not blow
# up on a nearly-faithful image, so it is the one that gates halos.
GATE_RING_GAIN_MAX = 0.20
GATE_RING_GAIN_WARN = 0.10
GATE_RING_CORR_MIN = -0.40    # below this the candidate is mushing edges


def load_rgb(path: Path) -> Image.Image:
    img = Image.open(path)
    img.load()
    return img.convert("RGB")


def to_gray(arr: np.ndarray) -> np.ndarray:
    """Rec.601 luma of an HxWx3 array, as float32."""
    a = arr.astype("float32")
    return 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]


def laplacian(gray: np.ndarray) -> np.ndarray:
    """4-neighbour Laplacian; borders are zero by construction."""
    lap = np.zeros_like(gray, dtype="float32")
    lap[1:-1, 1:-1] = (
        4.0 * gray[1:-1, 1:-1]
        - gray[:-2, 1:-1]
        - gray[2:, 1:-1]
        - gray[1:-1, :-2]
        - gray[1:-1, 2:]
    )
    return lap


def hf_energy(gray: np.ndarray) -> float:
    """Mean |Laplacian| - the high-frequency proxy used by the earlier runs."""
    return float(np.abs(laplacian(gray)).mean())


def local_sigma(gray: np.ndarray) -> float:
    """std of (gray - 3x3 box mean): grain amplitude."""
    g = gray.astype("float32")
    k, pad = 3, 1
    padded = np.pad(g, pad, mode="edge")
    c = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    box = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / np.float32(k * k)
    return float((g - box).std())


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype("float32") - b.astype("float32")) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0**2) / mse))


def rgb_to_ycbcr(arr: np.ndarray) -> np.ndarray:
    a = arr.astype("float32")
    y = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    cb = 128.0 - 0.168736 * a[:, :, 0] - 0.331264 * a[:, :, 1] + 0.5 * a[:, :, 2]
    cr = 128.0 + 0.5 * a[:, :, 0] - 0.418688 * a[:, :, 1] - 0.081312 * a[:, :, 2]
    return np.stack([y, cb, cr], axis=-1)


def normalize_text(text: str) -> str:
    return re.sub(r"[^A-ZА-Я0-9]", "", text.upper())


def ocr_readings(img: Image.Image, box: tuple[int, int, int, int]) -> list[str]:
    """Every normalized string tesseract can pull from one region.

    Leptonica cannot open files under /tmp on this machine, so the probe image
    is written to the home directory instead. Returns '' when tesseract is
    missing; otherwise a de-duplicated list, best-effort ordered by psm.
    """
    x, y, w, h = box
    crop = img.crop((x, y, x + w, y + h))
    probe = Path.home() / ".restore_gates_ocr.png"
    readings: list[str] = []
    try:
        for scale in OCR_SCALES:
            crop.resize((w * scale, h * scale), Image.LANCZOS).convert("L").save(probe)
            for psm in OCR_PSM:
                proc = subprocess.run(
                    ["tesseract", str(probe), "stdout", "--psm", str(psm), "-l", "rus+eng"],
                    capture_output=True, timeout=60,
                )
                if proc.returncode != 0:
                    continue
                # tesseract mixes diagnostics (and binary) into stderr.
                raw = proc.stdout.decode("utf-8", errors="replace")
                text = normalize_text(raw)
                if text and text not in readings:
                    readings.append(text)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    finally:
        probe.unlink(missing_ok=True)
    return readings


def ring_metrics(src: np.ndarray, cand: np.ndarray) -> tuple[float, float]:
    """(corr, gain) of (cand - src) against lap(src).

    ``corr`` is the cosine similarity: how aligned the difference is with the
    source's edges. It says nothing about size, so a nearly-faithful image can
    score high. ``gain`` is ``<d, L> / <L, L>`` - the fraction of source edge
    contrast the candidate re-adds - and is the scale-aware number to gate on.
    Positive = sharpening, ~0 = neutral, negative = blur.
    """
    diff = cand.astype("float32") - src.astype("float32")
    lap_src = laplacian(to_gray(src))
    d_gray = to_gray(diff)
    num = float(np.sum(d_gray * lap_src))
    norm_d = float(np.linalg.norm(d_gray))
    norm_l = float(np.linalg.norm(lap_src))
    corr = num / (norm_d * norm_l) if norm_d * norm_l > 1e-9 else 0.0
    energy_l = float(np.sum(lap_src * lap_src))
    gain = num / energy_l if energy_l > 1e-9 else 0.0
    return corr, gain


def align(cand: Image.Image, size: tuple[int, int]) -> Image.Image:
    if cand.size == size:
        return cand
    return cand.resize(size, Image.LANCZOS)


def evaluate(src_path: Path, cand_path: Path) -> dict:
    src_img = load_rgb(src_path)
    raw_cand = load_rgb(cand_path)
    cand_img = align(raw_cand, src_img.size)
    src = np.asarray(src_img, dtype="float32")
    cand = np.asarray(cand_img, dtype="float32")

    src_yc = rgb_to_ycbcr(src)
    cand_yc = rgb_to_ycbcr(cand)
    ring_corr, ring_gain = ring_metrics(src, cand)

    report: dict = {
        "source": str(src_path),
        "candidate": str(cand_path),
        "size_src": list(src_img.size),
        "size_cand": list(raw_cand.size),
        "psnr": round(psnr(src, cand), 2),
        "ring_corr": round(ring_corr, 4),
        "ring_gain": round(ring_gain, 4),
        "d_y": round(float(cand_yc[:, :, 0].mean() - src_yc[:, :, 0].mean()), 3),
        "chroma_mae": round(
            float(np.abs(cand_yc[:, :, 1:] - src_yc[:, :, 1:]).mean()), 3
        ),
        "hf_global": round(hf_energy(to_gray(cand)), 3),
        "hf_global_src": round(hf_energy(to_gray(src)), 3),
    }

    regions: dict[str, dict] = {}
    for name, (x, y, w, h) in REGIONS.items():
        sc = src[y : y + h, x : x + w]
        cc = cand[y : y + h, x : x + w]
        s_hf = hf_energy(to_gray(sc))
        c_hf = hf_energy(to_gray(cc))
        s_yc = rgb_to_ycbcr(sc)
        c_yc = rgb_to_ycbcr(cc)
        entry = {
            "hf_src": round(s_hf, 3),
            "hf": round(c_hf, 3),
            "ratio": round(c_hf / s_hf, 3) if s_hf > 1e-6 else None,
            "psnr": round(psnr(sc, cc), 2),
            "d_y": round(float(c_yc[:, :, 0].mean() - s_yc[:, :, 0].mean()), 3),
            "sigma_src": round(local_sigma(to_gray(sc)), 3),
            "sigma": round(local_sigma(to_gray(cc)), 3),
        }
        if name in OCR_REGIONS:
            src_readings = ocr_readings(src_img, (x, y, w, h))
            cand_readings = ocr_readings(cand_img, (x, y, w, h))
            entry["ocr_src_all"] = src_readings
            entry["ocr_all"] = cand_readings
            entry["ocr_src"] = src_readings[0] if src_readings else ""
            entry["ocr"] = cand_readings[0] if cand_readings else ""
            # None (not False) when the source itself cannot be read: advisory.
            entry["ocr_match"] = (
                bool(set(src_readings) & set(cand_readings)) if src_readings else None
            )
        regions[name] = entry
    report["regions"] = regions
    return report



def apply_gates(report: dict) -> None:
    """Fill report['fails'], report['warns'] and report['pass'] in place."""
    fails: list[str] = []
    warns: list[str] = []
    regions = report["regions"]

    if report["psnr"] < GATE_PSNR_DB:
        fails.append(f"psnr {report['psnr']} < {GATE_PSNR_DB}")
    if abs(report["d_y"]) > GATE_ABS_DY:
        fails.append(f"d_y {report['d_y']} outside +/-{GATE_ABS_DY}")
    if report["chroma_mae"] > GATE_CHROMA_MAE:
        fails.append(f"chroma_mae {report['chroma_mae']} > {GATE_CHROMA_MAE}")
    if report["ring_gain"] > GATE_RING_GAIN_MAX:
        fails.append(f"ring_gain {report['ring_gain']} > {GATE_RING_GAIN_MAX} (halos)")
    elif report["ring_gain"] > GATE_RING_GAIN_WARN:
        warns.append(f"ring_gain {report['ring_gain']} > {GATE_RING_GAIN_WARN} (sharpening)")
    if report["ring_corr"] < GATE_RING_CORR_MIN:
        fails.append(f"ring_corr {report['ring_corr']} < {GATE_RING_CORR_MIN} (mush)")

    # Grain: absolute noise amplitude in a deliberately featureless patch.
    flat = regions["sky_flat"]
    if flat["sigma"] > GATE_SIGMA_FLAT_MAX:
        fails.append(
            f"sigma[sky_flat] {flat['sigma']} > {GATE_SIGMA_FLAT_MAX} (grain)"
        )
    elif flat["sigma"] > flat["sigma_src"] + 0.15:
        warns.append(
            f"sigma[sky_flat] {flat['sigma']} vs source {flat['sigma_src']}"
        )

    # A vignette or exposure gradient shows up as *differing* regional luma
    # drift even after the global mean has been matched, so gate on both.
    for name, entry in regions.items():
        if abs(entry["d_y"]) > GATE_REGION_DY:
            fails.append(f"d_y[{name}] {entry['d_y']} outside +/-{GATE_REGION_DY} (gradient)")

    for name in SOFT_DETAIL_REGIONS:
        ratio = regions[name].get("ratio")
        if ratio is not None and ratio < GATE_HF_DETAIL_MIN:
            warns.append(
                f"hf[{name}] ratio {ratio} < {GATE_HF_DETAIL_MIN} (softened)"
            )
    for name in TEXT_REGIONS:
        if regions[name]["psnr"] < GATE_TEXT_PSNR:
            fails.append(
                f"psnr[{name}] {regions[name]['psnr']} < {GATE_TEXT_PSNR} (text re-rendered)"
            )
    for name in DETAIL_REGIONS:
        ratio = regions[name].get("ratio")
        if ratio is None:
            continue
        if ratio < GATE_HF_DETAIL_MIN:
            fails.append(f"hf[{name}] ratio {ratio} < {GATE_HF_DETAIL_MIN} (mush)")
        elif ratio > GATE_HF_DETAIL_MAX:
            warns.append(f"hf[{name}] ratio {ratio} > {GATE_HF_DETAIL_MAX} (noise/sharpen)")
    for name in OCR_REGIONS:
        entry = regions[name]
        if entry.get("ocr_match") is False:
            fails.append(
                f"ocr[{name}] {entry['ocr']!r} != {entry['ocr_src']!r}"
            )
        elif not entry.get("ocr") and entry.get("ocr_src"):
            warns.append(f"ocr[{name}] no text read from candidate")
    if not all(regions[n].get("ocr_src") for n in OCR_REGIONS):
        warns.append("source OCR incomplete - treat ocr gates as advisory")

    report["fails"] = fails
    report["warns"] = warns
    report["pass"] = not fails


def build_sheet(
    src_path: Path, cand_path: Path, out: Path, cols: list[str]
) -> None:
    """Stack [source | candidate | diff x4] strips for each region."""
    src_img = load_rgb(src_path)
    cand_img = align(load_rgb(cand_path), src_img.size)
    src = np.asarray(src_img, dtype="float32")
    cand = np.asarray(cand_img, dtype="float32")

    pad, label_h, gap = 12, 30, 14
    panel_w = 440
    tiles = []
    for name in cols:
        x, y, w, h = REGIONS[name]
        ph = int(h * (panel_w / w))
        sc = src_img.crop((x, y, x + w, y + h)).resize((panel_w, ph), Image.NEAREST)
        cc = cand_img.crop((x, y, x + w, y + h)).resize((panel_w, ph), Image.NEAREST)
        diff = np.abs(cand[y : y + h, x : x + w] - src[y : y + h, x : x + w])
        dc = Image.fromarray(np.clip(diff * 4.0, 0, 255).astype("uint8"))
        dc = dc.resize((panel_w, ph), Image.NEAREST)
        tiles.append((name, [sc, cc, dc]))

    total_w = pad * 2 + panel_w * 3 + gap * 2
    header_h = label_h
    total_h = pad + header_h + sum(
        label_h + panels[0].height + gap for _, panels in tiles
    )
    sheet = Image.new("RGB", (total_w, total_h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for i, label in enumerate(("source", "candidate", "|diff| x4")):
        draw.text((pad + i * (panel_w + gap), 8), label, fill=(200, 200, 200), font=font)

    y = pad + header_h
    for name, panels in tiles:
        draw.text((pad, y), name, fill=(255, 210, 90), font=font)
        y += label_h - 10
        for i, panel in enumerate(panels):
            sheet.paste(panel, (pad + i * (panel_w + gap), y))
        y += panels[0].height + gap
    sheet.save(out)


def print_table(reports: list[dict]) -> None:
    hdr = (
        f"{'candidate':36} {'psnr':>6} {'dY':>6} {'chroma':>7} {'gain':>6} "
        f"{'sigFlat':>8} {'hfGrav':>7} {'hfBadge':>8} {'ocr':>4} {'gate':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in reports:
        name = Path(r["candidate"]).name
        name = name if len(name) <= 35 else name[:32] + "..."
        regions = r["regions"]
        ocr_ok = (
            "ok"
            if all(regions[n].get("ocr_match") is not False for n in OCR_REGIONS)
            else "FAIL"
        )
        flat = regions["sky_flat"]
        grav = regions["gravel"].get("ratio") or 0.0
        badge = regions["badge"].get("ratio") or 0.0
        print(
            f"{name:36} {r['psnr']:6.2f} {r['d_y']:6.2f} {r['chroma_mae']:7.2f} "
            f"{r['ring_gain']:6.3f} {flat['sigma']:8.2f} {grav:7.2f} {badge:8.2f} "
            f"{ocr_ok:>4} {('PASS' if r['pass'] else 'FAIL'):>5}"
        )
    print()
    for r in reports:
        if r["fails"] or r["warns"]:
            print(f"== {Path(r['candidate']).name}")
            for item in r["fails"]:
                print(f"   FAIL  {item}")
            for item in r["warns"]:
                print(f"   warn  {item}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("candidates", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--sheet", type=Path, default=None)
    ap.add_argument(
        "--sheet-regions",
        default="badge,plate,gravel,grass,facade,wheel,sky",
        help="comma separated region names for the crop sheet",
    )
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
        apply_gates(report)
        reports.append(report)

    print_table(reports)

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

