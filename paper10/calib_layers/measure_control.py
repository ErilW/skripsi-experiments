#!/usr/bin/env python3
"""KONTROL: ukur ulang 330 crop ASLI (tanpa transformasi) dengan kendaraan
BICUBIC_x4_TUNED lewat measure_all_18 — harus mereproduksi baseline
measurements_sr_tuned.csv (mode BICUBIC_x4_TUNED, metode MIC_PY+ZERNIKE_LS).

Output: control_bicubic_x4.csv (skema sama dengan measurements_sr_tuned.csv,
mode = BICUBIC_x4_REPRO) + ringkasan selisih vs baseline di stdout.
"""
import csv, math, os, sys
from multiprocessing import Pool
import cv2
sys.path.insert(0, "/home/hatch/workspace/calib_layers")
sys.path.insert(0, "/home/hatch/workspace/exp_30nov/scripts")
from common import WS, GT, MMPP, tol
from methods_extra import measure_all_18

OUT = "/home/hatch/workspace/calib_layers/control_bicubic_x4.csv"
BASE_CSV = "/home/hatch/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv"
METHODS = ["MIC_PY", "ZERNIKE_LS"]

def list_crops():
    crops = []
    plat = os.path.join(WS, "skripsi-clean/data/plat")
    for cam in sorted(os.listdir(plat)):
        d = os.path.join(plat, cam)
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if not fname.endswith(".png"):
                continue
            stem = fname[:-4]
            hole = stem.rsplit("_", 1)[1]
            rest = stem[: -len(hole) - 1]
            photo_id = rest.split("_", 1)[1].lstrip("0") or "0"
            crops.append({"camera": cam, "photo_id": photo_id,
                          "hole_id": hole, "fname": fname,
                          "raw_path": os.path.join(d, fname)})
    d44 = os.path.join(WS, "exp_30nov/data/44cm/crops")
    for fname in sorted(os.listdir(d44)):
        if not fname.endswith(".png"):
            continue
        stem = fname[:-4]
        hole = stem.rsplit("_", 1)[1]
        rest = stem[: -len(hole) - 1]
        photo_id = rest.split("_", 1)[1].lstrip("0") or "0"
        crops.append({"camera": "webcam_4K_44cm", "photo_id": photo_id,
                      "hole_id": hole, "fname": fname,
                      "raw_path": os.path.join(d44, fname)})
    return sorted(crops, key=lambda c: (c["camera"], c["photo_id"], c["hole_id"]))

def work(c):
    gray0 = cv2.imread(c["raw_path"], cv2.IMREAD_GRAYSCALE)
    if gray0 is None:
        return c, None
    gray = cv2.resize(gray0, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    mmpp = MMPP[c["camera"]]
    res = measure_all_18(gray, 4.0, mmpp, kernel_scale=4.0)
    gt = GT[c["hole_id"]]
    rows = []
    for m in METHODS:
        dpx = res[m]
        d = dpx * mmpp / 4.0 if math.isfinite(dpx) else float("nan")
        bias = d - gt if math.isfinite(d) else float("nan")
        p = 1 if math.isfinite(bias) and abs(bias) <= tol(gt) else 0
        rows.append({"camera": c["camera"], "photo_id": c["photo_id"],
                     "hole_id": c["hole_id"], "gt_mm": gt,
                     "mode": "BICUBIC_x4_REPRO", "method": m,
                     "diameter_mm": "" if not math.isfinite(d) else round(d, 4),
                     "bias_mm": "" if not math.isfinite(bias) else round(bias, 4),
                     "pass": p})
    return c, rows

def main():
    crops = list_crops()
    print(f"n_crops={len(crops)}", flush=True)
    all_rows, missing = [], []
    with Pool(2) as pool:
        for i, (c, rows) in enumerate(pool.imap_unordered(work, crops)):
            if rows is None:
                missing.append(c["fname"]); continue
            all_rows.extend(rows)
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(crops)}", flush=True)
    all_rows.sort(key=lambda r: (r["camera"], int(r["photo_id"]), r["hole_id"], r["method"]))
    with open(OUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["camera","photo_id","hole_id","gt_mm",
                                           "mode","method","diameter_mm","bias_mm","pass"])
        wr.writeheader(); wr.writerows(all_rows)
    print(f"control -> {OUT} rows={len(all_rows)} missing={missing}", flush=True)
    # bandingkan vs baseline BICUBIC_x4_TUNED
    base = {}
    with open(BASE_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if r["mode"] == "BICUBIC_x4_TUNED" and r["method"] in METHODS:
                base[(r["camera"], r["photo_id"], r["hole_id"], r["method"])] = r
    diffs, pass_mismatch = [], 0
    for r in all_rows:
        k = (r["camera"], str(r["photo_id"]), r["hole_id"], r["method"])
        b = base.get(k)
        if b is None:
            print("  TIDAK ADA BASELINE:", k); continue
        if r["diameter_mm"] == "" or b["diameter_mm"] == "":
            diffs.append((k, None)); continue
        d = abs(float(r["diameter_mm"]) - float(b["diameter_mm"]))
        diffs.append((k, d))
        if str(r["pass"]) != str(b["pass"]):
            pass_mismatch += 1
            print(f"  PASS MISMATCH {k}: repro={r['pass']} base={b['pass']} d={r['diameter_mm']} vs {b['diameter_mm']}")
    vals = [d for _, d in diffs if d is not None]
    print(f"KONTROL vs baseline BICUBIC_x4_TUNED: n={len(vals)} "
          f"max|Δd|={max(vals):.4f} mean|Δd|={sum(vals)/len(vals):.5f} "
          f"nan={len(diffs)-len(vals)} pass_mismatch={pass_mismatch}", flush=True)

if __name__ == "__main__":
    main()
