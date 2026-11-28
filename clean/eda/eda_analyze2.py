#!/usr/bin/env python3
"""EDA 4: (a) bias RAW per varian pipeline (apakah bias hilang tanpa
blur+morph?); (b) halo: intensitas dekat tepi vs jauh (pelat); (c) uji
2K: skala-kalibrasi vs offset-px vs persen; (d) bias 'neither' x4."""
import csv
import glob
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import config  # noqa: E402

CROP_RE = re.compile(r"^(4K|2K|1080|720|X7|X3|IP17)_(\d+)_L(\d{2})\.png$")
MMPP = {"webcam_720": 0.30400, "webcam_1080": 0.20175, "webcam_2K": 0.15189,
        "webcam_4K": 0.10103, "X7": 0.12087, "X3": 0.05618, "IP17": 0.06729}
SETTING_OF = {"4K": "webcam_4K", "2K": "webcam_2K", "1080": "webcam_1080",
              "720": "webcam_720", "X7": "X7", "X3": "X3", "IP17": "IP17"}

# --- (a) bias RAW per varian dari eda_ablation.csv ---
ab = list(csv.DictReader(open(ROOT / "eda" / "eda_ablation.csv")))
agg = defaultdict(list)   # (setting, variant) -> err_mm RAW
agg4 = defaultdict(list)  # (setting, variant) -> err_mm Bicubic x4
for r in ab:
    s, v = r["setting"], r["variant"]
    lid = int(r["lid"])
    mmpp = MMPP[s]
    gt = config.GT[lid]
    if r["d_px_raw"]:
        agg[(s, v)].append((float(r["d_px_raw"]) - gt / mmpp) * mmpp)
    if r["d_px_bic4_native"]:
        agg4[(s, v)].append((float(r["d_px_bic4_native"]) - gt / mmpp) * mmpp)
print("=== (a) BIAS RAW (mm) per varian pipeline, per setting ===")
print(f"{'setting':12s} {'full':>8s} {'no_blur':>8s} {'no_morph':>8s} {'neither':>8s}")
for s in sorted(set(k[0] for k in agg)):
    line = f"{s:12s} "
    for v in ("full", "no_blur", "no_morph", "neither"):
        vals = agg[(s, v)]
        line += f"{sum(vals)/len(vals):+8.4f}"
    print(line)
print("=== (a2) BIAS Bicubic x4 (mm) per varian, per setting ===")
print(f"{'setting':12s} {'full':>8s} {'no_blur':>8s} {'no_morph':>8s} {'neither':>8s}")
for s in sorted(set(k[0] for k in agg4)):
    line = f"{s:12s} "
    for v in ("full", "no_blur", "no_morph", "neither"):
        vals = agg4[(s, v)]
        line += f"{sum(vals)/len(vals):+8.4f}"
    print(line)

# --- (b) halo: band luar dekat tepi vs jauh, dari mask Otsu RAW ---
files = sorted(glob.glob(str(ROOT / "data" / "plat" / "*" / "*.png")))
halo = defaultdict(list)
for f in files:
    fn = os.path.basename(f)
    m = CROP_RE.match(fn)
    s = SETTING_OF[m.group(1)]
    gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = binary.shape
    if binary[h // 2, w // 2] == 0:
        binary = cv2.bitwise_not(binary)
    # jarak dari tiap piksel ke lubang (distance transform di luar mask)
    inv = (binary == 0).astype(np.uint8)
    dist_out = cv2.distanceTransform(inv, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    mask = binary > 0
    near = gray[(dist_out >= 1) & (dist_out <= 3) & (~mask)]
    far = gray[(dist_out >= 10) & (~mask)]
    inside = gray[mask]
    if len(near) > 20 and len(far) > 20 and len(inside) > 20:
        halo[s].append((float(np.mean(near)), float(np.mean(far)),
                        float(np.mean(inside)), float(np.median(inside))))
print("\n=== (b) HALO (RAW): intensitas rata-rata ===")
print(f"{'setting':12s} {'near(1-3px)':>11s} {'far(>10px)':>10s} {'near-far':>9s} {'inside_mean':>11s} {'inside_med':>10s}")
for s in sorted(halo):
    rs = halo[s]
    n = np.mean([r[0] for r in rs]); fa = np.mean([r[1] for r in rs])
    im = np.mean([r[2] for r in rs]); md = np.mean([r[3] for r in rs])
    print(f"{s:12s} {n:11.1f} {fa:10.1f} {n-fa:+9.1f} {im:11.1f} {md:10.1f}")

# --- (c) uji 2K: apakah error = skala kalibrasi / offset px / persen? ---
per = list(csv.DictReader(open(ROOT / "eda" / "eda_pixel_budget.csv")))
print("\n=== (c) UJI 2K: error RAW per lubang dalam 3 satuan ===")
print(f"{'L':>4s} {'GT':>6s} {'err_mm':>8s} {'err_%':>7s} {'err_px':>7s}")
for lid in range(1, 12):
    rs = [r for r in per if r["setting"] == "webcam_2K" and int(r["lid"]) == lid]
    em = np.mean([float(r["err_mm_raw"]) for r in rs])
    ep = np.mean([float(r["err_px_raw"]) for r in rs])
    gt = config.GT[lid]
    print(f"L{lid:02d} {gt:6.2f} {em:+8.4f} {em/gt*100:+7.2f} {ep:+7.2f}")
# mm/px yang membuat bias 2K nol (jika error murni skala):
rs2 = [r for r in per if r["setting"] == "webcam_2K"]
mean_meas = np.mean([float(r["d_px_raw"]) * MMPP["webcam_2K"] for r in rs2])
mean_gt = np.mean([float(r["gt_mm"]) for r in rs2])
print(f"2K: rata-rata terukur {mean_meas:.4f} mm vs GT {mean_gt:.4f} mm -> "
      f"mm/px nol-bias = {MMPP['webcam_2K'] * mean_gt / mean_meas:.5f} "
      f"(dipakai {MMPP['webcam_2K']:.5f}, selisih {(1 - mean_gt/mean_meas)*100:.2f}%)")
# bandingkan: persen yang sama di setting lain
for s in sorted(set(r["setting"] for r in per)):
    rs = [r for r in per if r["setting"] == s]
    mm = np.mean([float(r["d_px_raw"]) * MMPP[s] for r in rs])
    gg = np.mean([float(r["gt_mm"]) for r in rs])
    print(f"{s:12s}: terukur/GT = {mm/gg:.4f} (nol-bias mm/px {MMPP[s]*gg/mm:.5f})")
