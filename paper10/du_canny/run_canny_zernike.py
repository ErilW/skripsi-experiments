#!/usr/bin/env python3
"""STRETCH GOAL Bagian A — pipeline Du yang sesungguhnya:
  titik Canny -> subpixel Zernike -> circle fit LSQ (kasa).

Berbeda dari ZERNIKE_LS yang ada (titik Zernike di atas kontur Otsu),
di sini titik awalnya adalah titik-titik Canny dari canny_points()
per sigma, lalu tiap titik di-subpixel-kan lewat zernike_points()
(patch N = factor*(5-1)+1 = 17, sama seperti ZERNIKE_LS N=5 di
sweep_methods; stride=2), lalu kasa LSQ. Syarat len(zpts) >= 12
(sama seperti ZERNIKE_LS di sweep_methods).

Grid sigma sama, mode sama, mm/px dan GT sama seperti run_canny_sweep.py.
Read-only terhadap skripsi-clean / exp_30nov. CPU saja, tanpa .pth.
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

from run_canny_sweep import (GT, MMPP, SIGMAS, FACTOR, SR_EDSR, RAW_CROPS,
                             OUTDIR, tol, list_crops)  # noqa: E402

N_PATCH = FACTOR * (5 - 1) + 1  # 17


def sweep_one_image(gray, mmpp):
    """Return {sigma: (diameter_mm, n_canny, n_zernike)}."""
    out = {}
    try:
        holes = battery.segment_crop(gray, 0, scale=float(FACTOR))
        hole = max(holes, key=lambda h: h["area"])
    except Exception:
        return {s: (float("nan"), 0, 0) for s in SIGMAS}
    for sg in SIGMAS:
        try:
            pts = battery.canny_points(gray, hole, sg, scale=float(FACTOR))
            if len(pts) < 20:
                out[sg] = (float("nan"), len(pts), 0)
                continue
            zpts = battery.zernike_points(gray, pts, N_PATCH, stride=2)
            if len(zpts) < 12:
                out[sg] = (float("nan"), len(pts), len(zpts))
                continue
            dpx = 2 * battery.kasa(zpts)[2]
            out[sg] = (dpx * mmpp / FACTOR, len(pts), len(zpts))
        except Exception:
            out[sg] = (float("nan"), 0, 0)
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
        res = {s: (float("nan"), 0, 0) for s in SIGMAS} if gray is None \
            else sweep_one_image(gray, mmpp)
        for sg in SIGMAS:
            d, nc, nz = res[sg]
            bias = d - gt if math.isfinite(d) else float("nan")
            p = 1 if math.isfinite(bias) and abs(bias) <= tol(gt) else 0
            rows.append({"camera": crop["camera"], "photo_id": crop["photo_id"],
                         "hole_id": crop["hole_id"], "gt_mm": gt, "mode": mode,
                         "sigma": sg, "n_canny": nc, "n_zernike": nz,
                         "diameter_mm": "" if not math.isfinite(d) else round(d, 4),
                         "bias_mm": "" if not math.isfinite(bias) else round(bias, 4),
                         "pass": p})
    return rows


def main():
    crops = list_crops()
    print(f"crops: {len(crops)}", flush=True)
    out_path = os.path.join(OUTDIR, "canny_zernike_results.csv")
    fields = ["camera", "photo_id", "hole_id", "gt_mm", "mode", "sigma",
              "n_canny", "n_zernike", "diameter_mm", "bias_mm", "pass"]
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
