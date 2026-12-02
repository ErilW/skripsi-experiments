#!/usr/bin/env python3
"""LAPIS 1 — distorsi lensa (undistort) — webcam 4K + 44cm SAJA.

Hanya kamera ini yang punya K/dist terverifikasi:
  A: intrinsic_4k_9view_v2  (K fx=3850, dist k1=0.0822 k2=-0.1920 k3=0.4259, rms 1.03)
  B: intrinsic_live_fixedK (K fx=3850, dist k1=0.0851 k2=-0.0723 k3=0,      rms 0.88)
Kamera lain (IP17/X3/X7/1080/2K/720): TIDAK ada K/dist, TIDAK ada set foto
CharUco multi-view -> tidak bisa dites (blocker, dilaporkan).

Alur per foto: undistort foto penuh (cv2.undistort, K baru = K lama) ->
pusat lubang dipetakan via cv2.undistortPoints -> crop ulang di domain
ter-undistort (box = box lama x skala lokal) -> bicubic 4x ->
measure_all_18 (kernel_scale=4) -> d_mm = d_px/4 * mmpp_eff,
mmpp_eff = mmpp_asli / s_lokal (s_lokal = px ter-undistort per px asli
di lubang itu). Kendaraan BICUBIC (EDSR .pth diblokir di VM);
pembanding = baseline BICUBIC_x4_TUNED.

Output: lapis1_measurements.csv (skema measurements_sr_tuned.csv),
mode BICUBIC_x4_UNDIST_A / _B.
"""
import csv, json, math, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/calib_layers")
sys.path.insert(0, "/home/hatch/workspace/exp_30nov/scripts")
from common import WS, GT, MMPP, tol, photo_path
from methods_extra import measure_all_18

OUT = "/home/hatch/workspace/calib_layers/lapis1_measurements.csv"
METHODS = ["MIC_PY", "ZERNIKE_LS"]
CAMS = ["webcam_4K", "webcam_4K_44cm"]

def load_intrinsic(path):
    d = json.load(open(path))
    K = np.array(d["K"], dtype=np.float64)
    dist = np.array(d["distCoeffs"], dtype=np.float64)
    return d["calibration_id"], K, dist

INTR = {
    "A": load_intrinsic(f"{WS}/user/drive_4k/intrinsic_4k.json"),
    "B": load_intrinsic(f"{WS}/user/drive_4k/latest/intrinsic_live.json"),
}

def load_boxes():
    boxes = {}
    with open("/home/hatch/workspace/calib_layers/boxes.csv", newline="") as f:
        for r in csv.DictReader(f):
            boxes[(r["camera"], r["photo_id"], r["hole_id"])] = r
    return boxes

def process_photo(args):
    cam, pid, variant = args
    cid, K, dist = INTR[variant]
    photo = cv2.imread(photo_path(cam, pid), cv2.IMREAD_GRAYSCALE)
    assert photo is not None, f"photo tidak terbaca {cam} {pid}"
    undist = cv2.undistort(photo, K, dist, None, K)
    boxes = load_boxes()
    mmpp = MMPP[cam]
    rows, notes = [], []
    for lid in sorted(GT, key=lambda h: int(h[1:])):
        b = boxes.get((cam, pid, lid))
        if b is None:
            notes.append(f"{cam}/{pid}/{lid}: no box"); continue
        cx, cy, size = float(b["cx"]), float(b["cy"]), int(b["size"])
        pts = np.array([[[cx, cy]], [[cx + 50.0, cy]]], dtype=np.float64)
        up = cv2.undistortPoints(pts, K, dist, None, K).reshape(2, 2)
        ucx, ucy = float(up[0][0]), float(up[0][1])
        s = float(np.hypot(*(up[1] - up[0])) / 50.0)
        nsize = int(round(size * s))
        x0 = int(round(ucx - nsize / 2.0)); y0 = int(round(ucy - nsize / 2.0))
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(undist.shape[1], x0 + nsize), min(undist.shape[0], y0 + nsize)
        if x1c - x0c < 20 or y1c - y0c < 20:
            notes.append(f"{cam}/{pid}/{lid}: crop terpotong habis di tepi"); continue
        crop = undist[y0c:y1c, x0c:x1c]
        gray = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        mmpp_eff = mmpp / s
        res = measure_all_18(gray, 4.0, mmpp_eff, kernel_scale=4.0)
        gt = GT[lid]
        for m in METHODS:
            dpx = res[m]
            d = dpx * mmpp_eff / 4.0 if math.isfinite(dpx) else float("nan")
            bias = d - gt if math.isfinite(d) else float("nan")
            p = 1 if math.isfinite(bias) and abs(bias) <= tol(gt) else 0
            rows.append({"camera": cam, "photo_id": pid, "hole_id": lid,
                         "gt_mm": gt, "mode": f"BICUBIC_x4_UNDIST_{variant}",
                         "method": m,
                         "diameter_mm": "" if not math.isfinite(d) else round(d, 4),
                         "bias_mm": "" if not math.isfinite(bias) else round(bias, 4),
                         "pass": p, "scale_local": round(s, 4)})
    return rows, notes

def main():
    boxes = load_boxes()
    print(f"boxes: {len(boxes)}", flush=True)
    jobs = []
    for cam in CAMS:
        for pid in sorted({k[1] for k in boxes if k[0] == cam}):
            for variant in ("A", "B"):
                jobs.append((cam, pid, variant))
    print(f"jobs: {len(jobs)} (foto x varian intrinsik)", flush=True)
    all_rows, all_notes = [], []
    with Pool(2) as pool:
        for i, (rows, notes) in enumerate(pool.imap_unordered(process_photo, jobs)):
            all_rows.extend(rows); all_notes.extend(notes)
            print(f"  {i+1}/{len(jobs)}", flush=True)
    all_rows.sort(key=lambda r: (r["camera"], int(r["photo_id"]), r["hole_id"], r["mode"], r["method"]))
    with open(OUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["camera","photo_id","hole_id","gt_mm",
                                           "mode","method","diameter_mm","bias_mm",
                                           "pass","scale_local"])
        wr.writeheader(); wr.writerows(all_rows)
    print(f"lapis1 -> {OUT} rows={len(all_rows)}", flush=True)
    for n in all_notes:
        print("  NOTE:", n)

if __name__ == "__main__":
    main()
