#!/usr/bin/env python3
"""EDA 5: (a) cincin bayangan: intensitas 1-3px di DALAM tepi vs pusat
lubang; (b) bias dasar ('neither' RAW) per lubang per setting."""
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

# (a) cincin bayangan
files = sorted(glob.glob(str(ROOT / "data" / "plat" / "*" / "*.png")))
ring = defaultdict(list)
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
    mask = binary > 0
    dist_in = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2,
                                    cv2.DIST_MASK_PRECISE)
    center = gray[dist_in >= 8]
    ring1 = gray[(dist_in >= 1) & (dist_in <= 2)]
    ring3 = gray[(dist_in >= 2) & (dist_in <= 4)]
    if len(center) > 20 and len(ring1) > 10:
        ring[s].append((float(np.mean(ring1)), float(np.mean(ring3)),
                        float(np.mean(center))))
print("=== (a) CINCIN BAYANGAN (RAW): intensitas di dalam tepi vs pusat ===")
print(f"{'setting':12s} {'1-2px dlm':>9s} {'2-4px dlm':>9s} {'pusat':>7s} {'pusat-(1-2px)':>13s}")
for s in sorted(ring):
    rs = ring[s]
    r1 = np.mean([r[0] for r in rs]); r3 = np.mean([r[1] for r in rs])
    c = np.mean([r[2] for r in rs])
    print(f"{s:12s} {r1:9.1f} {r3:9.1f} {c:7.1f} {c-r1:+13.1f}")

# (b) bias dasar per lubang
ab = list(csv.DictReader(open(ROOT / "eda" / "eda_ablation.csv")))
base = defaultdict(list)
for r in ab:
    if r["variant"] != "neither" or not r["d_px_raw"]:
        continue
    s = r["setting"]; lid = int(r["lid"])
    base[(s, lid)].append((float(r["d_px_raw"]) - config.GT[lid] / MMPP[s]) * MMPP[s])
print("\n=== (b) BIAS DASAR 'neither' RAW (mm) per lubang ===")
print(f"{'L':>4s} " + " ".join(f"{s:>10s}" for s in sorted(set(k[0] for k in base))))
for lid in range(1, 12):
    line = f"L{lid:02d} "
    for s in sorted(set(k[0] for k in base)):
        v = base[(s, lid)]
        line += f"{sum(v)/len(v):+10.4f}"
    print(line)
print("rata-rata |bias dasar| per setting:")
for s in sorted(set(k[0] for k in base)):
    vals = [sum(v)/len(v) for (ss, _), v in base.items() if ss == s]
    print(f"  {s:12s} mean={sum(vals)/len(vals):+.4f}  mean|.|={sum(abs(x) for x in vals)/len(vals):.4f}")
