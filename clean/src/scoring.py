"""Skor MIC untuk satu sel eksperimen (1 model x 1 skala).

Input: folder berisi crop hasil SR (nama file = crop_id + .png).
Output: baris CSV dengan kolom yang sama seperti scores_ablasi.csv
(crop_id, kamera, resolusi, foto, lid, gt, model, tier, skala,
varian_mic, metode, d_mm, error, status, note).

Rumus penggaris (sama seperti re-run/ablasi):
    d_mm = d_px / factor * mm_per_px
d_px di domain pixel crop hasil SR; dibagi factor (skala SR) kembali
ke pixel asli, dikali mm/px dari kalibrasi.

Varian yang dihitung per crop (sama seperti score_mic_ablasi.py):
- LS_KONTUR (stride 1)
- grid 30 varian: mask PRECISE/mask5/mask3 x parabola/nopara x
  offset -10/-5/0/5/10, + pick stagnan per (mask, parabola)
- app_MIC (Otsu + blur + morph close + komponen terdekat pusat,
  PRECISE + parabola) — varian utama untuk angka laporan.
"""
import csv
import json
import math
import os
import re
from pathlib import Path

import cv2
import numpy as np

import config
from src import battery as B
from src import mic as MICMOD

OFFSETS = [-10, -5, 0, 5, 10]
MASKS = [("PRECISE", cv2.DIST_MASK_PRECISE), ("mask5", 5), ("mask3", 3)]

CROP_RE = re.compile(r"^(4K|2K|1080|720|X7|X3|IP17)_(\d+)_L(\d{2})\.png$")


def parse_crop_id(filename):
    """Pecah nama file crop -> (kamera, resolusi, foto, lid).

    Webcam: 1080_235520_L01.png -> WEBCAM / 1080 / 235520.png / 1
    HP:     IP17_1795257144834_L01.png -> IP17 / native / ... / 1
    """
    m = CROP_RE.match(filename)
    if not m:
        raise ValueError(f"Nama crop tidak dikenal: {filename}")
    tag, foto, lid = m.group(1), m.group(2), int(m.group(3))
    if tag in ("4K", "2K", "1080", "720"):
        return "WEBCAM", tag, f"{foto}.png", lid
    return tag, "native", f"{foto}.png", lid


def _peak_offset(fm, f0, fp):
    denom = fm - 2.0 * f0 + fp
    if denom >= 0:
        return 0.0, f0
    offset = 0.5 * (fm - fp) / denom
    offset = float(np.clip(offset, -1.0, 1.0))
    peak = f0 - 0.25 * (fm - fp) * offset
    return offset, float(peak)


def mic_diameter_px(mask, masksize, parabola):
    """Diameter MIC (px, domain crop) dari mask biner uint8."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, masksize)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)
    if max_val <= 0:
        return float("nan")
    if not parabola:
        return 2.0 * float(max_val)
    h, w = dist.shape
    ix, iy = int(max_loc[0]), int(max_loc[1])
    radius = float(max_val)
    peak_x = peak_y = radius
    if 0 < ix < w - 1:
        _, peak_x = _peak_offset(float(dist[iy, ix - 1]), radius,
                                 float(dist[iy, ix + 1]))
    if 0 < iy < h - 1:
        _, peak_y = _peak_offset(float(dist[iy - 1, ix]), radius,
                                 float(dist[iy + 1, ix]))
    return float(peak_x + peak_y)


def score_crop(gray, factor, mm_per_px, kernel_scale=None):
    """Skor satu crop. Return dict varian -> diameter_px (domain crop).

    Args:
        gray: crop grayscale hasil SR/Bicubic/RAW.
        factor: faktor upscale crop ini vs RAW (1, 2, 3, 4).
        mm_per_px: mm per piksel kamera di domain gambar asli.
        kernel_scale: faktor scale kernel blur/close (audit pasca-SR
            30 Nov 2026). None = sama dengan factor (benar). Isi 1.0
            untuk reproduksi perilaku LAMA.

    Raises ValueError bila segmentasi rute grid gagal (tidak ada komponen).
    """
    if kernel_scale is None:
        kernel_scale = factor
    holes0 = B.segment_crop(gray, 0, scale=kernel_scale)
    if not holes0:
        raise ValueError("segment_crop(offset=0): tidak ada komponen lolos filter")
    hole0 = max(holes0, key=lambda h: h["area"])
    out = {}
    out["LS_KONTUR"] = 2.0 * float(B.kasa(hole0["contour"][::1])[2])
    sweep = {(mlab, para): {} for mlab, _ in MASKS for para in (False, True)}
    for off in OFFSETS:
        comp = B.comp_for_crop(gray, hole0, off, scale=kernel_scale)
        if comp is None:
            for key in sweep:
                sweep[key][off] = float("nan")
            continue
        x, y, w, h = comp["bbox"]
        mask = (comp["lab"][y:y + h, x:x + w] == comp["label"]).astype(np.uint8)
        for mlab, msize in MASKS:
            for para in (False, True):
                sweep[(mlab, para)][off] = mic_diameter_px(mask, msize, para)
    for (mlab, para), sw in sweep.items():
        pname = "para" if para else "nopara"
        for off, d in sw.items():
            out[f"grid_{mlab}_{pname}_off{off}"] = float(d)
        pick, _ = B.pick_stagnan(sw, mm_per_px / factor, 0)
        out[f"pick_{mlab}_{pname}"] = float(sw[pick])
    app = MICMOD.measure_hole_mic(gray, scale=kernel_scale)
    if "error" in app:
        out["app_MIC"] = float("nan")
        out["_app_error"] = app["error"]
    else:
        out["app_MIC"] = float(app["diameter_px"])
    return out


def score_cell(input_dir, model, scale, tier="", output_csv=None, calib=None,
               kernel_scale=None):
    """Skor satu sel (model x skala) dari folder crop hasil SR.

    Args:
        input_dir: folder berisi <crop_id>.png hasil upscale.
        model: nama model (RAW/BICUBIC/EDSR/HAT/Real-ESRGAN).
        scale: skala SR sel ini (1 untuk RAW, 2/3/4).
        tier: tier ukuran model ("" untuk RAW/Bicubic/Real-ESRGAN,
            baseline/full untuk EDSR, S/M/L untuk HAT).
        output_csv: bila diisi, baris ditulis ke CSV ini (append).
        calib: bila diisi, pakai kalibrasi ini untuk SEMUA crop
            (bukan dari nama file). Bila None, kalibrasi diambil
            dari nama file crop (kamera/resolusi).
        kernel_scale: faktor scale kernel (audit pasca-SR 30 Nov 2026).
            None = sama dengan scale (benar). Isi 1.0 untuk reproduksi
            perilaku LAMA.

    Returns:
        (n_ok, n_error, n_missing, rows) — rows = list dict baris CSV.
    """
    input_dir = Path(input_dir)
    files = sorted(p for p in input_dir.iterdir()
                   if p.suffix.lower() == ".png")
    rows = []
    n_ok = n_error = n_missing = 0
    for path in files:
        crop_id = path.stem
        try:
            kamera, resolusi, foto, lid = parse_crop_id(path.name)
        except ValueError as e:
            rows.append(_row(crop_id, "", "", "", 0, model, tier, scale,
                             "", "", float("nan"), float("nan"),
                             "ERROR", str(e)))
            n_error += 1
            continue
        mm_key = resolusi if kamera == "WEBCAM" else kamera
        mm_per_px = (config.MM_PER_PX[calib] if calib is not None
                     else config.MM_PER_PX[mm_key])
        gt = config.GT[lid]
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            rows.append(_row(crop_id, kamera, resolusi, foto, lid, model,
                             tier, scale, "", "", float("nan"), float("nan"),
                             "ERROR", "imread None"))
            n_error += 1
            continue
        try:
            diameters = score_crop(gray, scale, mm_per_px,
                                   kernel_scale=kernel_scale)
        except Exception as e:  # noqa: BLE001 - catat lalu lanjut
            rows.append(_row(crop_id, kamera, resolusi, foto, lid, model,
                             tier, scale, "", "", float("nan"), float("nan"),
                             "ERROR", f"{type(e).__name__}: {e}"))
            n_error += 1
            continue
        n_ok += 1
        for varian, d_px in diameters.items():
            if varian.startswith("_"):
                continue
            metode = "MIC" if varian != "LS_KONTUR" else "LS_KONTUR"
            d_mm = d_px / scale * mm_per_px if not math.isnan(d_px) else float("nan")
            err = d_mm - gt if not math.isnan(d_mm) else float("nan")
            rows.append(_row(crop_id, kamera, resolusi, foto, lid, model,
                             tier, scale, varian, metode, d_mm, err, "OK", ""))
    if output_csv is not None:
        _write_csv(output_csv, rows)
    print(f"sel {model} x{scale}: ok {n_ok} crop, error {n_error}, "
          f"baris {len(rows)}", flush=True)
    return n_ok, n_error, n_missing, rows


def _row(crop_id, kamera, resolusi, foto, lid, model, tier, skala,
         varian_mic, metode, d_mm, error, status, note):
    return {
        "crop_id": crop_id, "kamera": kamera, "resolusi": resolusi,
        "foto": foto, "lid": lid, "gt": config.GT.get(lid, ""),
        "model": model, "tier": tier, "skala": skala,
        "varian_mic": varian_mic, "metode": metode,
        "d_mm": "" if (isinstance(d_mm, float) and math.isnan(d_mm)) else round(d_mm, 4),
        "error": "" if (isinstance(error, float) and math.isnan(error)) else round(error, 4),
        "status": status, "note": note,
    }


COLUMNS = ["crop_id", "kamera", "resolusi", "foto", "lid", "gt", "model",
           "tier", "skala", "varian_mic", "metode", "d_mm", "error",
           "status", "note"]


def _write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if not exists:
            w.writeheader()
        w.writerows(rows)
