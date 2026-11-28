#!/usr/bin/env python3
"""EDA 6: uji akhir mekanisme per lubang.
(a) increment per lubang (full - neither) di RAW dan di Bicubic x4,
    lalu prediksi shift = inc_x4 - inc_raw vs shift teramati.
(b) kekasaran tepi mask Otsu (circularity 4*pi*A/P^2) per lubang."""
import csv
import glob
import math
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

ab = list(csv.DictReader(open(ROOT / "eda" / "eda_ablation.csv")))
# err per (setting, lid, variant, scale)
err = defaultdict(list)
for r in ab:
    s, lid, v = r["setting"], int(r["lid"]), r["variant"]
    mmpp = MMPP[s]
    gt = config.GT[lid]
    if r["d_px_raw"]:
        err[(s, lid, v, 1)].append((float(r["d_px_raw"]) - gt / mmpp) * mmpp)
    if r["d_px_bic4_native"]:
        err[(s, lid, v, 4)].append((float(r["d_px_bic4_native"]) - gt / mmpp) * mmpp)

def mean(key):
    v = err[key]
    return sum(v) / len(v) if v else float("nan")

print("=== (a) INCREMENT per lubang (mm): inc_raw, inc_x4, shift prediksi vs teramati ===")
print(f"{'setting':12s} {'L':>4s} {'inc_raw':>8s} {'inc_x4':>8s} {'pred_shift':>10s} {'obs_shift':>9s} {'resid':>7s}")
for s in sorted(set(k[0] for k in err)):
    for lid in range(1, 12):
        inc_raw = mean((s, lid, "full", 1)) - mean((s, lid, "neither", 1))
        inc_x4 = mean((s, lid, "full", 4)) - mean((s, lid, "neither", 4))
        pred = inc_x4 - inc_raw
        obs = mean((s, lid, "full", 4)) - mean((s, lid, "full", 1))
        print(f"{s:12s} L{lid:02d} {inc_raw:+8.4f} {inc_x4:+8.4f} {pred:+10.4f} {obs:+9.4f} {obs-pred:+7.4f}")

# (b) circularity mask Otsu (tanpa blur/morph) per lubang
files = sorted(glob.glob(str(ROOT / "data" / "plat" / "*" / "*.png")))
circ = defaultdict(list)
for f in files:
    fn = os.path.basename(f)
    m = CROP_RE.match(fn)
    s = SETTING_OF[m.group(1)]
    lid = int(m.group(3))
    gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = binary.shape
    if binary[h // 2, w // 2] == 0:
        binary = cv2.bitwise_not(binary)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        continue
    centre = np.array([w / 2.0, h / 2.0])
    best, bd = None, None
    for lab in range(1, n):
        if stats[lab, cv2.CC_STAT_AREA] < 30:
            continue
        d = float(np.hypot(*(cents[lab] - centre)))
        if bd is None or d < bd:
            best, bd = lab, d
    if best is None:
        continue
    mask = np.where(labels == best, 255, 0).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        continue
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    per = cv2.arcLength(c, True)
    if per > 0:
        circ[(s, lid)].append(4 * math.pi * area / (per * per))
print("\n=== (b) CIRCULARITY mask Otsu mentah (1.0 = lingkaran sempurna) ===")
print(f"{'L':>4s} " + " ".join(f"{s:>10s}" for s in sorted(set(k[0] for k in circ))))
for lid in range(1, 12):
    line = f"L{lid:02d} "
    for s in sorted(set(k[0] for k in circ)):
        v = circ[(s, lid)]
        line += f"{sum(v)/len(v):10.3f}"
    print(line)
