#!/usr/bin/env python3
"""Workstream 3 — LANGKAH 2: ukur ulang dengan / tanpa koreksi flat-field.

Kendaraan:
  EDSR  : crop SR EDSR_x4 (sudah 4x) -> ukur langsung (faktor 4.0).
  RAW   : crop RAW -> bagi patch medan (1x) -> bicubic 4x -> ukur.
Koreksi: patch medan iluminasi E1 (polinomial orde-2 per foto, dari
illumination_fields.json) pada box crop itu, dinormalisasi per-crop ke
mean 1 (jadi koreksi HANYA menghilangkan kemiringan/gradien di dalam
crop, bukan menggeser level kecerahan global — level global tidak
mempengaruhi MIC (Otsu scale-invariant) dan hanya lewat ambang k_min
di Zernike, jadi level dipertahankan agar perbandingan bersih).
  corrected = clip(round(gray / patch_norm), 0, 255).

Pengukuran: HANYA MIC_PY + ZERNIKE_LS, lewat jalur cepat yang
mereplikasi persis measure_all_18:
  MIC_PY     = mic.measure_hole_mic(gray, scale=4.0)["diameter_px"]
  ZERNIKE_LS = sweep N=[5,7,9,11] zernike_points(gray, contour,
               4.0*(N-1)+1) -> 2*kasa(pts)[2], pick_stagnan(mmpp/4, 5)
  dengan hole = max(segment_crop(gray, 0, scale=4.0), key=area).
Jalur ini sudah diverifikasi menghasilkan nilai IDENTIK dengan
measure_all_18 pada 3 crop uji; kontrol penuh (EDSR_x4_NOCORR vs
measurements_sr_tuned.csv EDSR_x4) dicek di langkah analisis.

TIDAK mengubah code eksperimen lain; hanya membaca.
Output (ditulis incremental, tahan terhadap proses mati di tengah):
  flatfield_measurements.csv — skema measurements_sr_tuned.csv
  flatfield_patch_stats.csv  — statistik patch medan per crop
"""
import csv, json, math, os, sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, "/home/hatch/workspace/calib_layers")
sys.path.insert(0, "/home/hatch/workspace/exp_30nov/scripts")
sys.path.insert(0, os.path.expanduser("~/workspace/skripsi-clean/src"))
import battery  # noqa: E402
import mic  # noqa: E402
from battery import segment_crop, zernike_points, kasa, pick_stagnan  # noqa: E402
from common import WS, GT, MMPP, tol  # noqa: E402

OUTDIR = "/home/hatch/workspace/residual_spread/flatfield"
EDSR_DIR = f"{WS}/exp_30nov/data/sr_kaggle/full_4x_330/output/edsr-baseline_x4"
PREFIX2CAM = {"1080": "webcam_1080", "2K": "webcam_2K", "4K": "webcam_4K",
              "4K44": "webcam_4K_44cm", "720": "webcam_720",
              "IP17": "IP17", "X3": "X3", "X7": "X7"}
METHODS = ["MIC_PY", "ZERNIKE_LS"]
FACTOR = 4.0

FIELDS = json.load(open(f"{OUTDIR}/illumination_fields.json"))
BOXES = {}
with open("/home/hatch/workspace/calib_layers/boxes.csv", newline="") as f:
    for r in csv.DictReader(f):
        BOXES[(r["camera"], r["photo_id"], r["hole_id"])] = r

def raw_crop_path(cam, stem):
    if cam == "webcam_4K_44cm":
        return f"{WS}/exp_30nov/data/44cm/crops/{stem}.png"
    return f"{WS}/skripsi-clean/data/plat/{cam}/{stem}.png"

def parse_stem(stem):
    parts = stem.split("_")
    cam = PREFIX2CAM[parts[0]]
    pid = parts[1].lstrip("0") or "0"
    return cam, pid, parts[2]

def field_patch(cam, pid, size, x, y, scale_to):
    """Patch medan ternormalisasi per-crop (mean 1) pada box (x,y,size),
    di-resize ke (scale_to, scale_to) bila diminta. Kembalikan patch +
    statistik patch mentah relatif terhadap mean plat."""
    fld = FIELDS[f"{cam}/{pid}"]
    W, H = fld["W"], fld["H"]
    coef = np.array(fld["coef"], float)
    xs = (x + np.arange(size) + 0.5 - W / 2) / (W / 2)
    ys = (y + np.arange(size) + 0.5 - H / 2) / (H / 2)
    UU, VV = np.meshgrid(xs, ys)
    F = (coef[0] + coef[1] * UU + coef[2] * VV + coef[3] * UU * UU
         + coef[4] * UU * VV + coef[5] * VV * VV)
    raw_stats = {"patch_mean_vs_plate": float(F.mean() / fld["norm_mean_plate"]),
                 "patch_std_pct": float(F.std() / F.mean() * 100),
                 "patch_min": float(F.min() / F.mean()),
                 "patch_max": float(F.max() / F.mean())}
    Pn = F / F.mean()
    raw_stats["patch_range_pct_after_mean1"] = float((Pn.max() - Pn.min()) * 100)
    if scale_to is not None and scale_to != size:
        Pn = cv2.resize(Pn.astype(np.float32), (scale_to, scale_to),
                        interpolation=cv2.INTER_LINEAR).astype(np.float64)
    return Pn, raw_stats

def fast_measure(gray, mmpp):
    hole = max(segment_crop(gray, 0, scale=FACTOR), key=lambda h: h["area"])
    sw = {}
    for N in [5, 7, 9, 11]:
        pts = zernike_points(gray, hole["contour"], FACTOR * (N - 1) + 1)
        sw[N] = 2 * kasa(pts)[2] if len(pts) >= 12 else float("nan")
    pick, _ = pick_stagnan(sw, mmpp / FACTOR, 5)
    zer = float(sw.get(pick, float("nan")))
    res = mic.measure_hole_mic(gray, scale=FACTOR)
    micd = float(res["diameter_px"]) if "diameter_px" in res else float("nan")
    return {"MIC_PY": micd, "ZERNIKE_LS": zer}

def rows_for(dpx_dict, cam, pid, hole, mode):
    gt = GT[hole]; mmpp = MMPP[cam]
    rows = []
    for m in METHODS:
        dpx = dpx_dict[m]
        d = dpx * mmpp / FACTOR if math.isfinite(dpx) else float("nan")
        bias = d - gt if math.isfinite(d) else float("nan")
        p = 1 if math.isfinite(bias) and abs(bias) <= tol(gt) else 0
        rows.append({"camera": cam, "photo_id": pid, "hole_id": hole,
                     "gt_mm": gt, "mode": mode, "method": m,
                     "diameter_mm": "" if not math.isfinite(d) else round(d, 4),
                     "bias_mm": "" if not math.isfinite(bias) else round(bias, 4),
                     "pass": p})
    return rows

def work_edsr(stem):
    cam, pid, hole = parse_stem(stem)
    gray = cv2.imread(os.path.join(EDSR_DIR, stem + ".png"), cv2.IMREAD_GRAYSCALE)
    assert gray is not None, stem
    b = BOXES[(cam, pid, hole)]
    x, y, size = int(b["x"]), int(b["y"]), int(b["size"])
    patch, stats = field_patch(cam, pid, size, x, y, gray.shape[0])
    assert patch.shape == gray.shape, (stem, patch.shape, gray.shape)
    corr = np.clip(np.rint(gray.astype(np.float64) / patch), 0, 255).astype(np.uint8)
    mmpp = MMPP[cam]
    r0 = fast_measure(gray, mmpp)
    r1 = fast_measure(corr, mmpp)
    stats_row = {"vehicle": "EDSR", "camera": cam, "photo_id": pid,
                 "hole_id": hole, **{k: round(v, 4) for k, v in stats.items()}}
    return (rows_for(r0, cam, pid, hole, "EDSR_x4_NOCORR")
            + rows_for(r1, cam, pid, hole, "EDSR_x4_FLAT"), stats_row)

def work_raw(stem):
    cam, pid, hole = parse_stem(stem)
    gray0 = cv2.imread(raw_crop_path(cam, stem), cv2.IMREAD_GRAYSCALE)
    assert gray0 is not None, stem
    b = BOXES[(cam, pid, hole)]
    x, y, size = int(b["x"]), int(b["y"]), int(b["size"])
    assert gray0.shape == (size, size), (stem, gray0.shape, size)
    patch, stats = field_patch(cam, pid, size, x, y, None)
    corr0 = np.clip(np.rint(gray0.astype(np.float64) / patch), 0, 255).astype(np.uint8)
    gray = cv2.resize(gray0, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    grayc = cv2.resize(corr0, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    mmpp = MMPP[cam]
    r0 = fast_measure(gray, mmpp)
    r1 = fast_measure(grayc, mmpp)
    stats_row = {"vehicle": "RAW", "camera": cam, "photo_id": pid,
                 "hole_id": hole, **{k: round(v, 4) for k, v in stats.items()}}
    return (rows_for(r0, cam, pid, hole, "BICUBIC_x4_NOCORR")
            + rows_for(r1, cam, pid, hole, "BICUBIC_x4_FLAT"), stats_row)

MEAS_FIELDS = ["camera", "photo_id", "hole_id", "gt_mm", "mode", "method",
               "diameter_mm", "bias_mm", "pass"]
STAT_FIELDS = ["vehicle", "camera", "photo_id", "hole_id",
               "patch_mean_vs_plate", "patch_std_pct", "patch_min", "patch_max",
               "patch_range_pct_after_mean1"]

def run(vehicle, stems):
    meas_path = f"{OUTDIR}/flatfield_measurements.csv"
    stat_path = f"{OUTDIR}/flatfield_patch_stats.csv"
    for p, fields in ((meas_path, MEAS_FIELDS), (stat_path, STAT_FIELDS)):
        if not os.path.exists(p):
            with open(p, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()
    fn = work_edsr if vehicle == "EDSR" else work_raw
    done = 0
    with Pool(2) as pool:
        for i, (rows, srow) in enumerate(pool.imap_unordered(fn, stems)):
            with open(meas_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=MEAS_FIELDS).writerows(rows)
            with open(stat_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=STAT_FIELDS).writerow(srow)
            done += 1
            if done % 25 == 0:
                print(f"  {vehicle}: {done}/{len(stems)}", flush=True)
    print(f"{vehicle} selesai: {done} crop", flush=True)

def main():
    vehicle = sys.argv[1] if len(sys.argv) > 1 else "EDSR"
    stems = sorted(f[:-4] for f in os.listdir(EDSR_DIR) if f.endswith(".png"))
    assert len(stems) == 330, f"EDSR png = {len(stems)}"
    for s in stems:
        cam, pid, hole = parse_stem(s)
        assert (cam, pid, hole) in BOXES, f"tidak ada box: {s}"
        if vehicle == "RAW":
            assert os.path.exists(raw_crop_path(cam, s)), f"tidak ada RAW: {s}"
    print(f"vehicle={vehicle} n={len(stems)}", flush=True)
    run(vehicle, stems)

if __name__ == "__main__":
    main()
