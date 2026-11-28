#!/usr/bin/env python3
"""Hitung ulang RAW + Bicubic x2/x3/x4 untuk SEMUA 286 crop, dari crop langsung.

Perintah Eril 28 Nov 2026 09:33 WIB: "Datanya dihitung lagi" dengan
pemisahan per foto (tanpa rata-rata n=4). Script ini HANYA menghitung
mode yang bisa dihitung di VM tanpa bobot .pth: RAW dan Bicubic.
EDSR/HAT/Real-ESRGAN tidak dihitung di sini (butuh load .pth, izin
Eril belum ada; skornya ada di scores.csv PC Eril).

Pengukuran = app_MIC (src/mic.py: Otsu + blur 5x5 + morph close 5x5 +
komponen terdekat pusat + distanceTransform PRECISE). Sama persis dengan
scoring.py, sudah tervalidasi mereplikasi tabel Eril sampai 0,0001 mm.

Keluaran: results/<setting>/<MODE>/scores.csv dengan format kolom yang
sama seperti run_inference.py (varian_mic=app_MIC, metode=MIC), supaya
summarize_per_photo.py bisa membaca langsung.

Pemakaian:
    python recompute_raw_bicubic.py
"""
import csv
import re
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.mic import measure_hole_mic  # noqa: E402

CROP_RE = re.compile(r"^(.+)_([^_]+)_L(\d+)\.png$")

# tag crop -> (setting, kamera, resolusi, calib)
TAG_MAP = {
    "4K": ("WEBCAM_4K", "WEBCAM", "4K", "4K"),
    "2K": ("WEBCAM_2K", "WEBCAM", "2K", "2K"),
    "1080": ("WEBCAM_1080", "WEBCAM", "1080", "1080"),
    "720": ("WEBCAM_720", "WEBCAM", "720", "720"),
    "X7": ("X7", "X7", "", "X7"),
    "X3": ("X3", "X3", "", "X3"),
    "IP17": ("IP17", "IP17", "", "IP17"),
}

HEADER = ["crop_id", "kamera", "resolusi", "foto", "lid", "gt", "model",
          "tier", "skala", "varian_mic", "metode", "d_mm", "error",
          "status", "note"]


def mic_d_mm(image, mm_per_px):
    r = measure_hole_mic(image)
    if "error" in r:
        return None, r["error"]
    return r["diameter_px"] * mm_per_px, ""


def main():
    crops = sorted(config.PLAT_DIR.rglob("*.png"))
    print(f"Crop ditemukan: {len(crops)} (target {config.N_CROPS_TOTAL})")
    rows = {}  # (setting, mode) -> [row dict]
    n_ok = n_fail = 0
    for p in crops:
        m = CROP_RE.match(p.name)
        if not m:
            print(f"  SKIP nama tidak cocok: {p.name}")
            continue
        tag, foto, lid_s = m.group(1), m.group(2), m.group(3)
        lid = int(lid_s)
        setting, kamera, resolusi, calib = TAG_MAP[tag]
        mm = config.MM_PER_PX[calib]
        gt = config.GT[lid]
        crop_id = p.stem
        im = cv2.imread(str(p))
        if im is None:
            print(f"  GAGAL baca: {p}")
            n_fail += 1
            continue
        modes = [("RAW", "", 1, None)]
        for s in (2, 3, 4):
            modes.append(("BICUBIC", "", s, s))
        for model, tier, skala, up in modes:
            if up is None:
                d_mm, err = mic_d_mm(im, mm)
            else:
                big = cv2.resize(im, None, fx=up, fy=up,
                                 interpolation=cv2.INTER_CUBIC)
                d_up, err = mic_d_mm(big, mm)
                d_mm = None if d_up is None else d_up / up
            key = (setting, f"{model}_x{skala}")
            rows.setdefault(key, [])
            if d_mm is None:
                n_fail += 1
                rows[key].append({
                    "crop_id": crop_id, "kamera": kamera,
                    "resolusi": resolusi, "foto": foto, "lid": lid,
                    "gt": gt, "model": model, "tier": tier,
                    "skala": skala, "varian_mic": "app_MIC",
                    "metode": "MIC", "d_mm": "", "error": "",
                    "status": "FAIL", "note": err})
            else:
                n_ok += 1
                rows[key].append({
                    "crop_id": crop_id, "kamera": kamera,
                    "resolusi": resolusi, "foto": foto, "lid": lid,
                    "gt": gt, "model": model, "tier": tier,
                    "skala": skala, "varian_mic": "app_MIC",
                    "metode": "MIC", "d_mm": f"{d_mm:.4f}",
                    "error": f"{d_mm - gt:+.4f}",
                    "status": "OK", "note": ""})
    for (setting, mode), rs in sorted(rows.items()):
        out = config.RESULTS_DIR / setting / mode / "scores.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=HEADER)
            w.writeheader()
            for r in sorted(rs, key=lambda r: (r["lid"], r["foto"])):
                w.writerow(r)
        n = sum(1 for r in rs if r["status"] == "OK")
        print(f"  {setting}/{mode}: {n}/{len(rs)} OK -> {out}")
    print(f"SELESAI: {n_ok} pengukuran OK, {n_fail} GAGAL.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
