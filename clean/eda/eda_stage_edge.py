#!/usr/bin/env python3
"""EDA 3: (a) ablasi tahap pipeline -> tahap mana yang menimbulkan shift
upscaling; (b) profil tepi lubang -> halo / lebar transisi per setting.

Tidak ada bobot .pth; hanya Bicubic + MIC + statistik piksel.
"""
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
from src import mic as MICMOD  # noqa: E402

CROP_RE = re.compile(r"^(4K|2K|1080|720|X7|X3|IP17)_(\d+)_L(\d{2})\.png$")
MMPP = {"webcam_720": 0.30400, "webcam_1080": 0.20175, "webcam_2K": 0.15189,
        "webcam_4K": 0.10103, "X7": 0.12087, "X3": 0.05618, "IP17": 0.06729}
SETTING_OF = {"4K": "webcam_4K", "2K": "webcam_2K", "1080": "webcam_1080",
              "720": "webcam_720", "X7": "X7", "X3": "X3", "IP17": "IP17"}


def segment_variant(gray, blur=True, morph=True):
    """Salinan segment_hole_mask dengan saklar blur/morph."""
    img = cv2.GaussianBlur(gray, (5, 5), 0) if blur else gray
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = binary.shape
    if binary[h // 2, w // 2] == 0:
        binary = cv2.bitwise_not(binary)
    if morph:
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    centre = np.array([w / 2.0, h / 2.0])
    best, best_d = None, None
    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] < 30:
            continue
        d = float(np.hypot(*(centroids[label] - centre)))
        if best_d is None or d < best_d:
            best, best_d = label, d
    if best is None:
        return None
    return np.where(labels == best, 255, 0).astype(np.uint8)


def mic_d_variant(gray, blur=True, morph=True):
    mask = segment_variant(gray, blur, morph)
    if mask is None:
        return None
    r = MICMOD.maximum_inscribed_circle(mask)
    if r is None:
        return None
    return float(2.0 * r[2])


def edge_profile(gray):
    """Profil intensitas garis horizontal lewat pusat lubang (mask Otsu).
    Return: inside, outside, transisi_px (20-80%), overshoot (max di luar
    tepi minus inside), otsu_thr."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = gray.shape
    cy = h // 2
    line = gray[cy, :].astype(float)
    # Cari tepi: piksel terang (lubang) di tengah; tepi kiri = transisi
    # gelap->terang saat berjalan dari kiri ke tengah.
    mid = w // 2
    # plateau dalam: 20% tengah garis; plateau luar: 10% ujung kiri+kanan
    inside = float(np.median(line[int(w * 0.4):int(w * 0.6)]))
    outside = float(np.median(np.concatenate([line[:max(3, w // 10)],
                                              line[-max(3, w // 10):]])))
    lo, hi = min(inside, outside), max(inside, outside)
    if hi - lo < 10:
        return None
    # tepi kiri: posisi pertama dari kiri melewati 20% dan 80% rentang
    t20 = lo + 0.2 * (hi - lo)
    t80 = lo + 0.8 * (hi - lo)
    rising = inside > outside
    x20 = x80 = None
    for x in range(0, mid):
        v = line[x]
        if rising:
            if x20 is None and v >= t20:
                x20 = x
            if v >= t80:
                x80 = x
                break
        else:
            if x20 is None and v <= t20:
                x20 = x
            if v <= t80:
                x80 = x
                break
    if x20 is None or x80 is None:
        return None
    # overshoot: intensitas maksimum 3 px tepat di luar tepi vs inside
    x_edge = x80
    seg = line[max(0, x_edge - 6):max(0, x_edge - 1)] if rising else line[x_edge + 1:x_edge + 7]
    over = float(np.max(seg)) - inside if rising and len(seg) else 0.0
    return {"inside": inside, "outside": outside, "thr": float(thr),
            "trans_px": float(abs(x80 - x20)), "overshoot": over}


def main():
    out_dir = ROOT / "eda"
    files = sorted(glob.glob(str(ROOT / "data" / "plat" / "*" / "*.png")))
    variants = [("full", True, True), ("no_blur", False, True),
                ("no_morph", True, False), ("neither", False, False)]
    ab_rows = []
    ep_rows = []
    for i, f in enumerate(files):
        fn = os.path.basename(f)
        m = CROP_RE.match(fn)
        setting = SETTING_OF[m.group(1)]
        lid = int(m.group(3))
        mmpp = MMPP[setting]
        gt = config.GT[lid]
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        h, w = gray.shape
        # --- profil tepi (RAW) ---
        ep = edge_profile(gray)
        if ep is not None:
            ep_rows.append({"setting": setting, "lid": lid, "crop": fn, **ep})
        # --- ablasi tahap ---
        up4 = cv2.resize(gray, (round(w * 4), round(h * 4)),
                         interpolation=cv2.INTER_CUBIC)
        for name, blur, morph in variants:
            d_raw = mic_d_variant(gray, blur, morph)
            d_up = mic_d_variant(up4, blur, morph)
            row = {"setting": setting, "lid": lid, "crop": fn, "variant": name,
                   "d_px_raw": None if d_raw is None else round(d_raw, 2),
                   "d_px_bic4_native": None if d_up is None else round(d_up / 4.0, 2),
                   "shift_mm": None if (d_raw is None or d_up is None)
                   else round((d_up / 4.0 - d_raw) * mmpp, 4)}
            ab_rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)}")
    with open(out_dir / "eda_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ab_rows[0].keys()))
        w.writeheader()
        w.writerows(ab_rows)
    with open(out_dir / "eda_edge.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
        w.writeheader()
        w.writerows(ep_rows)
    # Agregat ablasi per setting x varian
    agg = defaultdict(list)
    for r in ab_rows:
        if r["shift_mm"] is not None:
            agg[(r["setting"], r["variant"])].append(r["shift_mm"])
    print("\n=== ABLASI: shift Bicubic x4 (mm), rata-rata per setting x varian ===")
    print(f"{'setting':12s} " + " ".join(f"{v:>9s}" for v, _, _ in variants))
    for s in sorted(set( k[0] for k in agg)):
        line = f"{s:12s} "
        for v, _, _ in variants:
            vals = agg[(s, v)]
            line += f"{sum(vals)/len(vals):+9.4f}"
        print(line)
    print("\n=== ABLASI: shift per lubang, varian full vs neither (mm) ===")
    agg2 = defaultdict(list)
    for r in ab_rows:
        if r["shift_mm"] is not None:
            agg2[(r["setting"], r["lid"], r["variant"])].append(r["shift_mm"])
    print(f"{'L':>4s} " + " ".join(f"{s:>16s}" for s in
          sorted(set(k[0] for k in agg2))))
    for lid in range(1, 12):
        for v in ("full", "neither"):
            line = f"L{lid:02d} {v:>7s} "
            for s in sorted(set(k[0] for k in agg2)):
                vals = agg2[(s, lid, v)]
                line += f"{sum(vals)/len(vals):+16.4f}" if vals else f"{'--':>16s}"
            print(line)
    # Agregat profil tepi per setting
    eagg = defaultdict(list)
    for r in ep_rows:
        eagg[r["setting"]].append(r)
    print("\n=== PROFIL TEPI (RAW), rata-rata per setting ===")
    print(f"{'setting':12s} {'inside':>7s} {'outside':>8s} {'thr':>6s} {'trans_px':>9s} {'overshoot':>10s} {'n':>3s}")
    for s in sorted(eagg):
        rs = eagg[s]
        print(f"{s:12s} {sum(r['inside'] for r in rs)/len(rs):7.1f} "
              f"{sum(r['outside'] for r in rs)/len(rs):8.1f} "
              f"{sum(r['thr'] for r in rs)/len(rs):6.1f} "
              f"{sum(r['trans_px'] for r in rs)/len(rs):9.2f} "
              f"{sum(r['overshoot'] for r in rs)/len(rs):10.2f} {len(rs):3d}")


if __name__ == "__main__":
    main()
