#!/usr/bin/env python3
"""Workstream 2 — fitting profil tepi erf/Gaussian untuk pengukuran lubang.

Tujuan: apakah posisi tepi dari FIT (bukan threshold/Otsu) mengurangi
sebaran (SD) dan mengalahkan ZERNIKE_LS + scale2 (280/330, LOPO)?

Metode per crop (gambar SR EDSR_x4, 2632x2632):
  1. Pusat awal: Kasa fit pada kontur Otsu dari battery.segment_crop
     (scale=4.0) — segmentasi HANYA sebagai titik awal; posisi tepi
     akhir sepenuhnya dari fit erf.
  2. Profil intensitas radial di 72 sudut (tiap 5 derajat), jendela
     r0 +/- 70 px (skala 4x), langkah 0.5 px, interpolasi bilinear.
     Lubang terang di dalam (~170) vs plat gelap di luar (~8), jadi
     model: I(r) = a - b*erf((r-r0)/(sqrt(2)*sigma)) + c*(r-r0).
     Suku linear c menyerap kemiringan latar / rim terang di dalam tepi.
  3. Pass 1: fit tiap sudut -> titik tepi (theta, r_edge); Kasa pada
     titik tepi -> pusat yang diperbaiki.
     Pass 2: ulangi sampling dari pusat baru; diameter dari MEDIAN
     r_edge 72 sudut (robust terhadap sudut outlier).
  Varian yang ikut dicatat per crop:
     ERF       = median r_edge pass-2, model erf+linear (primer)
     ERF_PLAIN = median r_edge pass-2, model erf tanpa suku linear
     ERF_KASA  = radius Kasa dari titik tepi pass-2
     ERF_MEAN  = satu fit erf+linear pada profil rata-rata 72 sudut
  Konversi mm: diameter_mm = 2 * r_px * mmpp / 4  (FACTOR=4, sama
  seperti measurements_sr_tuned.csv).

Kriteria valid satu sudut: fit konvergen, 0.5<=sigma<=25,
|r0-r_init|<=25 px, amplitudo b>=20, RMSE<=25. Crop dinyatakan
gagal bila <36/72 sudut valid DAN fit profil-rata-rata juga gagal;
crop gagal -> diameter NaN (dihitung sebagai TIDAK LULUS di skor,
dan dilaporkan jumlahnya).

CPU saja, tanpa GPU, tanpa load .pth, tanpa Kaggle.
Read-only terhadap skripsi-clean / exp_30nov; output hanya ke
direktori ini.
"""
import csv
import math
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erf

sys.path.insert(0, os.path.expanduser("~/workspace/skripsi-clean/src"))
import battery  # noqa: E402

BASE = os.path.expanduser("~/workspace")
SR_EDSR = os.path.join(BASE, "exp_30nov/data/sr_kaggle/full_4x_330/output/edsr-baseline_x4")
RAW_CROPS = os.path.join(BASE, "exp_30nov/data/sr_modal_inputs/crops")
OUTDIR = os.path.join(BASE, "residual_spread/erf_edge_fit")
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
FACTOR = 4
N_ANG = 72
HALF_WIN = 70.0
STEP = 0.5
MIN_VALID = 36


def erf_model(r, a, b, r0, s):
    return a - b * erf((r - r0) / (np.sqrt(2.0) * s))


def erf_lin(r, a, b, r0, s, c):
    return a - b * erf((r - r0) / (np.sqrt(2.0) * s)) + c * (r - r0)


def sample_ray(gray, cx, cy, theta, r_init):
    rs = np.arange(r_init - HALF_WIN, r_init + HALF_WIN + 1e-9, STEP)
    xs = (cx + rs * np.cos(theta)).astype(np.float32).reshape(1, -1)
    ys = (cy + rs * np.sin(theta)).astype(np.float32).reshape(1, -1)
    v = cv2.remap(gray, xs, ys, cv2.INTER_LINEAR)[0].astype(float)
    return rs, v


def fit_profile(rs, v, r_init, use_linear=True):
    """Fit erf(+linear) pada satu profil. Return (r0, sigma, rmse) atau None."""
    i_in = float(np.mean(v[:20]))
    i_out = float(np.mean(v[-20:]))
    a0 = (i_in + i_out) / 2.0
    b0 = (i_in - i_out) / 2.0
    if b0 < 20:  # kontras terlalu kecil, bukan tepi yang jelas
        return None
    try:
        if use_linear:
            p, _ = curve_fit(
                erf_lin, rs, v, p0=[a0, b0, r_init, 3.0, 0.0],
                bounds=([0, 10, r_init - 25, 0.5, -2],
                        [255, 200, r_init + 25, 25, 2]),
                maxfev=3000)
            pred = erf_lin(rs, *p)
            r0, s = float(p[2]), float(p[3])
        else:
            p, _ = curve_fit(
                erf_model, rs, v, p0=[a0, b0, r_init, 3.0],
                bounds=([0, 10, r_init - 25, 0.5],
                        [255, 200, r_init + 25, 25]),
                maxfev=2000)
            pred = erf_model(rs, *p)
            r0, s = float(p[2]), float(p[3])
    except Exception:
        return None
    rmse = float(np.sqrt(np.mean((pred - v) ** 2)))
    if not (0.5 <= s <= 25 and abs(r0 - r_init) <= 25 and rmse <= 25):
        return None
    return r0, s, rmse


def fit_angles(gray, cx, cy, r_init, use_linear=True):
    """Fit semua sudut. Return (r_edges, sigmas, rmses, mean_profile_rs,
    mean_profile_v) — r_edges berisi NaN untuk sudut yang tidak valid."""
    angs = np.deg2rad(np.arange(N_ANG) * 360.0 / N_ANG)
    r_edges = np.full(N_ANG, np.nan)
    sigmas = np.full(N_ANG, np.nan)
    rmses = np.full(N_ANG, np.nan)
    profs = []
    rs_ref = None
    for k, th in enumerate(angs):
        rs, v = sample_ray(gray, cx, cy, th, r_init)
        profs.append(v)
        if rs_ref is None:
            rs_ref = rs
        f = fit_profile(rs, v, r_init, use_linear)
        if f is not None:
            r_edges[k], sigmas[k], rmses[k] = f
    mean_v = np.mean(np.array(profs), axis=0)
    return r_edges, sigmas, rmses, rs_ref, mean_v


def work(crop):
    cam, photo_id, hole = crop["camera"], crop["photo_id"], crop["hole_id"]
    fname = crop["fname"]
    gt = GT[hole]
    mmpp = MMPP[cam]
    row = {"camera": cam, "photo_id": photo_id, "hole_id": hole, "gt_mm": gt,
           "d_erf_mm": "", "d_erf_plain_mm": "", "d_erf_kasa_mm": "",
           "d_erf_mean_mm": "", "n_valid_rays": 0, "sd_ray_px": "",
           "med_sigma_px": "", "med_rmse": "", "status": "fail"}
    gray = cv2.imread(os.path.join(SR_EDSR, fname), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        row["status"] = "fail_no_image"
        return row
    try:
        holes = battery.segment_crop(gray, 0, scale=float(FACTOR))
        if not holes:
            row["status"] = "fail_no_segment"
            return row
        h = max(holes, key=lambda x: x["area"])
        cx0, cy0, rk = battery.kasa(h["contour"])
        if not np.isfinite(rk) or rk <= 0:
            cx0, cy0, rk = h["cx"], h["cy"], h["r"]
    except Exception as e:
        row["status"] = f"fail_segment_exc:{type(e).__name__}"
        return row

    # ---- pass 1: erf+linear per sudut dari pusat kontur ----
    r1, _, _, rs_ref, mean_v = fit_angles(gray, cx0, cy0, rk, use_linear=True)
    ok1 = np.isfinite(r1)
    # ---- fit profil rata-rata (varian + fallback) ----
    d_mean = np.nan
    fm = fit_profile(rs_ref, mean_v, rk, use_linear=True)
    if fm is not None:
        d_mean = 2 * fm[0] * mmpp / FACTOR
    if ok1.sum() < MIN_VALID:
        # fallback: hanya profil rata-rata
        if np.isfinite(d_mean):
            row.update(d_erf_mean_mm=round(float(d_mean), 4),
                       status="fallback_mean_only")
        else:
            row["status"] = "fail_few_valid_rays"
        return row
    # pusat diperbaiki dari titik tepi pass 1
    angs = np.deg2rad(np.arange(N_ANG) * 360.0 / N_ANG)
    ex = cx0 + r1[ok1] * np.cos(angs[ok1])
    ey = cy0 + r1[ok1] * np.sin(angs[ok1])
    pts = np.column_stack([ex, ey])
    try:
        cx2, cy2, rk2 = battery.kasa(pts)
        if not np.isfinite(rk2) or rk2 <= 0 or np.hypot(cx2 - cx0, cy2 - cy0) > 20:
            cx2, cy2, rk2 = cx0, cy0, float(np.nanmedian(r1))
    except Exception:
        cx2, cy2, rk2 = cx0, cy0, float(np.nanmedian(r1))

    # ---- pass 2: erf+linear + erf plain dari pusat baru ----
    r2, s2, e2, rs2, mean_v2 = fit_angles(gray, cx2, cy2, rk2, use_linear=True)
    ok2 = np.isfinite(r2)
    r2p, _, _, _, _ = fit_angles(gray, cx2, cy2, rk2, use_linear=False)
    ok2p = np.isfinite(r2p)
    fm2 = fit_profile(rs2, mean_v2, rk2, use_linear=True)
    d_mean2 = 2 * fm2[0] * mmpp / FACTOR if fm2 is not None else np.nan
    if ok2.sum() < MIN_VALID:
        if np.isfinite(d_mean2):
            row.update(d_erf_mean_mm=round(float(d_mean2), 4),
                       status="fallback_mean_only_p2")
        else:
            row["status"] = "fail_few_valid_rays_p2"
        return row
    # Kasa pada titik tepi pass 2
    ex2 = cx2 + r2[ok2] * np.cos(angs[ok2])
    ey2 = cy2 + r2[ok2] * np.sin(angs[ok2])
    try:
        _, _, rkasa2 = battery.kasa(np.column_stack([ex2, ey2]))
    except Exception:
        rkasa2 = np.nan
    med_r = float(np.nanmedian(r2))
    med_rp = float(np.nanmedian(r2p)) if ok2p.sum() >= MIN_VALID else np.nan
    row.update(
        d_erf_mm=round(2 * med_r * mmpp / FACTOR, 4),
        d_erf_plain_mm=(round(2 * med_rp * mmpp / FACTOR, 4)
                        if np.isfinite(med_rp) else ""),
        d_erf_kasa_mm=(round(2 * float(rkasa2) * mmpp / FACTOR, 4)
                       if np.isfinite(rkasa2) else ""),
        d_erf_mean_mm=(round(float(d_mean2), 4)
                       if np.isfinite(d_mean2) else ""),
        n_valid_rays=int(ok2.sum()),
        sd_ray_px=round(float(np.nanstd(r2)), 3),
        med_sigma_px=round(float(np.nanmedian(s2)), 3),
        med_rmse=round(float(np.nanmedian(e2)), 3),
        status="ok")
    return row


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


FIELDS = ["camera", "photo_id", "hole_id", "gt_mm", "d_erf_mm",
          "d_erf_plain_mm", "d_erf_kasa_mm", "d_erf_mean_mm",
          "n_valid_rays", "sd_ray_px", "med_sigma_px", "med_rmse", "status"]


def main():
    crops = list_crops()
    print(f"crops: {len(crops)}", flush=True)
    out_path = os.path.join(OUTDIR, "erf_fit_results.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        with Pool(4) as pool:
            for i, row in enumerate(pool.imap_unordered(work, crops, chunksize=2)):
                w.writerow(row)
                if (i + 1) % 50 == 0:
                    print(f"  {i + 1}/{len(crops)} crops", flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
