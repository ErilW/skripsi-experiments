#!/usr/bin/env python3
"""EDA 1: pixel budget + upscaling shift, dihitung langsung dari crop.

Untuk tiap crop (286): ukur app_MIC pada RAW, Bicubic x2, Bicubic x4
(cv2.INTER_CUBIC, sama seperti src/sr.py). d_mm = d_px/scale * mm_per_px.
Tidak ada bobot .pth yang di-load; hanya Bicubic + MIC.

Output:
  eda_pixel_budget.csv      (per crop)
  eda_pixel_budget_agg.csv  (per setting x lubang, rata-rata 4 foto)
"""
import csv
import glob
import os
import re
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import config  # noqa: E402
from src import mic as MICMOD  # noqa: E402

CROP_RE = re.compile(r"^(4K|2K|1080|720|X7|X3|IP17)_(\d+)_L(\d{2})\.png$")
MMPP = {
    "webcam_720": 0.30400, "webcam_1080": 0.20175, "webcam_2K": 0.15189,
    "webcam_4K": 0.10103, "X7": 0.12087, "X3": 0.05618, "IP17": 0.06729,
}
SETTING_OF = {"4K": "webcam_4K", "2K": "webcam_2K", "1080": "webcam_1080",
              "720": "webcam_720", "X7": "X7", "X3": "X3", "IP17": "IP17"}


def mic_d(gray):
    r = MICMOD.measure_hole_mic(gray)
    if "error" in r:
        return None
    return float(r["diameter_px"])


def otsu_thr(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(thr)


def main():
    out_dir = ROOT / "eda"
    out_dir.mkdir(exist_ok=True)
    rows = []
    files = sorted(glob.glob(str(ROOT / "data" / "plat" / "*" / "*.png")))
    print(f"crops: {len(files)}")
    for i, f in enumerate(files):
        fn = os.path.basename(f)
        m = CROP_RE.match(fn)
        tag, foto, lid = m.group(1), m.group(2), int(m.group(3))
        setting = SETTING_OF[tag]
        mmpp = MMPP[setting]
        gt = config.GT[lid]
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        h, w = gray.shape
        d_raw = mic_d(gray)
        d_b2 = d_b4 = None
        if d_raw is not None:
            up2 = cv2.resize(gray, (round(w * 2), round(h * 2)),
                             interpolation=cv2.INTER_CUBIC)
            up4 = cv2.resize(gray, (round(w * 4), round(h * 4)),
                             interpolation=cv2.INTER_CUBIC)
            r2 = mic_d(up2)
            r4 = mic_d(up4)
            d_b2 = (r2 / 2.0) if r2 is not None else None
            d_b4 = (r4 / 4.0) if r4 is not None else None
        exp_px = gt / mmpp
        row = {
            "setting": setting, "lid": lid, "foto": foto, "crop": fn,
            "crop_w": w, "crop_h": h, "gt_mm": gt, "mm_per_px": mmpp,
            "expected_px": round(exp_px, 2),
            "otsu_thr": otsu_thr(gray),
            "d_px_raw": None if d_raw is None else round(d_raw, 2),
            "err_px_raw": None if d_raw is None else round(d_raw - exp_px, 2),
            "err_mm_raw": None if d_raw is None else round((d_raw - exp_px) * mmpp, 4),
            "d_px_bic2": None if d_b2 is None else round(d_b2, 2),
            "err_mm_bic2": None if d_b2 is None else round((d_b2 - exp_px) * mmpp, 4),
            "d_px_bic4": None if d_b4 is None else round(d_b4, 2),
            "err_mm_bic4": None if d_b4 is None else round((d_b4 - exp_px) * mmpp, 4),
            "shift_mm_bic2": None if (d_raw is None or d_b2 is None) else round((d_b2 - d_raw) * mmpp, 4),
            "shift_mm_bic4": None if (d_raw is None or d_b4 is None) else round((d_b4 - d_raw) * mmpp, 4),
            "shift_px_bic4": None if (d_raw is None or d_b4 is None) else round(d_b4 - d_raw, 2),
        }
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)}")
    with open(out_dir / "eda_pixel_budget.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # Agregat per setting x lubang
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[(r["setting"], r["lid"])].append(r)
    agg_rows = []
    for (setting, lid), rs in sorted(agg.items()):
        def mean(key):
            v = [r[key] for r in rs if r[key] is not None]
            return round(sum(v) / len(v), 4) if v else None
        def n_ok(key):
            return sum(1 for r in rs if r[key] is not None)
        agg_rows.append({
            "setting": setting, "lid": lid, "n": len(rs),
            "n_raw_ok": n_ok("d_px_raw"), "n_bic4_ok": n_ok("d_px_bic4"),
            "gt_mm": rs[0]["gt_mm"], "mm_per_px": rs[0]["mm_per_px"],
            "expected_px": rs[0]["expected_px"],
            "d_px_raw_mean": mean("d_px_raw"),
            "err_px_raw_mean": mean("err_px_raw"),
            "err_mm_raw_mean": mean("err_mm_raw"),
            "err_mm_bic2_mean": mean("err_mm_bic2"),
            "err_mm_bic4_mean": mean("err_mm_bic4"),
            "shift_mm_bic2_mean": mean("shift_mm_bic2"),
            "shift_mm_bic4_mean": mean("shift_mm_bic4"),
            "shift_px_bic4_mean": mean("shift_px_bic4"),
            "otsu_thr_mean": mean("otsu_thr"),
        })
    with open(out_dir / "eda_pixel_budget_agg.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        w.writerows(agg_rows)
    n_fail_raw = sum(1 for r in rows if r["d_px_raw"] is None)
    n_fail_b4 = sum(1 for r in rows if r["d_px_bic4"] is None)
    print(f"selesai: {len(rows)} baris, gagal RAW={n_fail_raw}, gagal Bicubic x4={n_fail_b4}")


if __name__ == "__main__":
    main()
