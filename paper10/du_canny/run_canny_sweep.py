#!/usr/bin/env python3
"""BAGIAN A — sweep threshold Canny (Du 2026 kontribusi 1), image-level.

Replikasi persis pipeline tuned measure_tuned.py:
  factor=4, kernel_scale=4.0, mm/px per kamera dari MMPP, GT penggaris,
  diameter_mm = diameter_px * mmpp / factor.
Metode: CANNY_LS via battery.canny_points(gray, hole, sigma, scale=4.0)
  + kasa LSQ, syarat len(pts) >= 20 (sama seperti sweep_methods).
Mode: EDSR_x4 (PNG SR Kaggle) dan BICUBIC_x4_TUNED (cv2.INTER_CUBIC 4x
  dari crop RAW).
Grid sigma: [0.1, 0.15, 0.2, 0.25, 0.33, 0.4, 0.5, 0.65, 0.8].

Read-only terhadap skripsi-clean / exp_30nov: hanya import battery dan
baca PNG. Output ditulis ke direktori kerja ini saja.
Tidak me-load file .pth. CPU saja.
"""
import csv
import math
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser("~/workspace/skripsi-clean/src"))
import battery  # noqa: E402

BASE = os.path.expanduser("~/workspace/exp_30nov")
RAW_CROPS = os.path.join(BASE, "data/sr_modal_inputs/crops")
SR_EDSR = os.path.join(BASE, "data/sr_kaggle/full_4x_330/output/edsr-baseline_x4")
OUTDIR = os.path.expanduser("~/workspace/paper10_techniques/du_canny")
os.makedirs(OUTDIR, exist_ok=True)

GT = {"L01": 14.23, "L02": 15.4, "L03": 3.4, "L04": 6.4, "L05": 13.26,
      "L06": 7.29, "L07": 10.30, "L08": 10.87, "L09": 5.4, "L10": 8.3,
      "L11": 12.3}
MMPP = {"webcam_4K": 0.10103, "webcam_2K": 0.15189, "webcam_1080": 0.20175,
        "webcam_720": 0.30400, "X7": 0.12087, "X3": 0.05618, "IP17": 0.06729,
        "webcam_4K_44cm": 0.11372}
PREFIX2CAM = {"1080": "webcam_1080", "2K": "webcam_2K", "4K": "webcam_4K",
              "720": "webcam_720", "IP17": "IP17", "X3": "X3", "X7": "X7",
              "4K44": "webcam_4K_44cm"}
SIGMAS = [0.1, 0.15, 0.2, 0.25, 0.33, 0.4, 0.5, 0.65, 0.8]
FACTOR = 4


def tol(gt):
    if gt < 5:
        return 0.05
    if gt < 10:
        return 0.1
    return 0.2


def parse_fname(fname):
    stem = fname[:-4]
    hole = stem.rsplit("_", 1)[1]
    rest = stem[: -len(hole) - 1]
    prefix, photo_id = rest.split("_", 1)
    return PREFIX2CAM[prefix], photo_id, hole


def list_crops():
    crops = []
    for fname in sorted(os.listdir(RAW_CROPS)):
        if not fname.endswith(".png"):
            continue
        cam, photo_id, hole = parse_fname(fname)
        crops.append({"camera": cam, "photo_id": photo_id, "hole_id": hole,
                      "fname": fname})
    return crops


def sweep_one_image(gray, mmpp, gt):
    """Return {sigma: diameter_mm} CANNY_LS untuk satu gambar 4x."""
    out = {}
    try:
        holes = battery.segment_crop(gray, 0, scale=float(FACTOR))
        hole = max(holes, key=lambda h: h["area"])
    except Exception:
        return {s: float("nan") for s in SIGMAS}
    for sg in SIGMAS:
        try:
            pts = battery.canny_points(gray, hole, sg, scale=float(FACTOR))
            if len(pts) < 20:
                out[sg] = float("nan")
                continue
            dpx = 2 * battery.kasa(pts)[2]
            out[sg] = dpx * mmpp / FACTOR
        except Exception:
            out[sg] = float("nan")
    return out


def work(crop):
    raw = cv2.imread(os.path.join(RAW_CROPS, crop["fname"]),
                     cv2.IMREAD_GRAYSCALE)
    mmpp = MMPP[crop["camera"]]
    gt = GT[crop["hole_id"]]
    rows = []
    imgs = {}
    sr_path = os.path.join(SR_EDSR, crop["fname"])
    imgs["EDSR_x4"] = cv2.imread(sr_path, cv2.IMREAD_GRAYSCALE)
    if raw is not None:
        imgs["BICUBIC_x4_TUNED"] = cv2.resize(
            raw, None, fx=FACTOR, fy=FACTOR, interpolation=cv2.INTER_CUBIC)
    for mode, gray in imgs.items():
        if gray is None:
            res = {s: float("nan") for s in SIGMAS}
        else:
            res = sweep_one_image(gray, mmpp, gt)
        for sg in SIGMAS:
            d = res[sg]
            bias = d - gt if math.isfinite(d) else float("nan")
            p = 1 if math.isfinite(bias) and abs(bias) <= tol(gt) else 0
            rows.append({"camera": crop["camera"], "photo_id": crop["photo_id"],
                         "hole_id": crop["hole_id"], "gt_mm": gt, "mode": mode,
                         "sigma": sg,
                         "diameter_mm": "" if not math.isfinite(d) else round(d, 4),
                         "bias_mm": "" if not math.isfinite(bias) else round(bias, 4),
                         "pass": p})
    return rows


def main():
    crops = list_crops()
    print(f"crops: {len(crops)}", flush=True)
    out_path = os.path.join(OUTDIR, "canny_sweep_results.csv")
    fields = ["camera", "photo_id", "hole_id", "gt_mm", "mode", "sigma",
              "diameter_mm", "bias_mm", "pass"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        with Pool(4) as pool:
            for i, rows in enumerate(pool.imap_unordered(work, crops, chunksize=4)):
                w.writerows(rows)
                if (i + 1) % 50 == 0:
                    print(f"  {i + 1}/{len(crops)} crops", flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
