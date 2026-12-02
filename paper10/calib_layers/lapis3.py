#!/usr/bin/env python3
"""LAPIS 3 — perspektif (rectify): warp foto penuh ke kanonik plat
(registrasi PLATE_F6D7492A, 963x951) SEBELUM crop dan ukur.

Homografi per foto: DITURUNKAN per foto dari pusat lubang terdeteksi
(box centers dari boxes.csv) -> pusat kanonik registrasi (via gt_l_id).
H = cv2.findHomography(src, dst, 0); residu reproyeksi dilaporkan per foto.
TIDAK ada H_px2mm per foto plat yang tersimpan — H kalibrasi papan catur
yang ada (calibration_4k.json dsb.) memetakan px->mm papan, bukan px foto
plat -> kanonik plat, jadi tidak bisa dipakai langsung.

Skala warp dijaga setara resolusi asli: S = median skala lokal H
(px foto per px kanonik); kanvas = 963*S x 951*S agar tidak ada
downscale yang membuang informasi. Pusat baru = pusat kanonik * S;
radius baru = radius kanonik * S; box baru = 6.2 * radius baru
(rasio box/radius yang sama dengan crop asli — dicek dari boxes.csv).
mmpp_eff per lubang = mmpp_asli / s_lokal (s_lokal dari H_warp di lubang itu).

Kendaraan BICUBIC 4x (EDSR .pth diblokir di VM); pembanding baseline
BICUBIC_x4_TUNED. Output: lapis3_measurements.csv (+ lapis3_homography.csv
berisi H + residu per foto).
"""
import csv, json, math, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/calib_layers")
sys.path.insert(0, "/home/hatch/workspace/exp_30nov/scripts")
from common import WS, GT, MMPP, tol, photo_path
from methods_extra import measure_all_18

OUT = "/home/hatch/workspace/calib_layers/lapis3_measurements.csv"
HOUT = "/home/hatch/workspace/calib_layers/lapis3_homography.csv"
METHODS = ["MIC_PY", "ZERNIKE_LS"]

def load_boxes():
    boxes = {}
    with open("/home/hatch/workspace/calib_layers/boxes.csv", newline="") as f:
        for r in csv.DictReader(f):
            boxes[(r["camera"], r["photo_id"], r["hole_id"])] = r
    return boxes

def load_canonical():
    reg = json.load(open(f"{WS}/claim_audit_29nov_v2/registration_PLATE_F6D7492A_GT_fixed.json"))
    canon = {}  # L-id -> (x, y, radius)
    for h in reg["holes"]:
        canon[h["gt_l_id"]] = (float(h["center"][0]), float(h["center"][1]),
                               float(h["radius"]))
    assert set(canon) == set(GT), set(canon) ^ set(GT)
    return canon, reg["canonical_size"]

def apply_H(H, pts):
    pts = np.asarray(pts, dtype=np.float64)
    hom = np.column_stack([pts, np.ones(len(pts))])
    out = (H @ hom.T).T
    return out[:, :2] / out[:, 2:3]

def process_photo(args):
    cam, pid = args
    boxes = load_boxes()
    canon, (CW, CH) = load_canonical()
    photo = cv2.imread(photo_path(cam, pid), cv2.IMREAD_GRAYSCALE)
    assert photo is not None, f"photo tidak terbaca {cam} {pid}"
    lids = sorted(GT, key=lambda h: int(h[1:]))
    src, dst = [], []
    for lid in lids:
        b = boxes.get((cam, pid, lid))
        assert b is not None, f"no box {cam}/{pid}/{lid}"
        src.append([float(b["cx"]), float(b["cy"])])
        dst.append([canon[lid][0], canon[lid][1]])
    src = np.array(src); dst = np.array(dst)
    H, _ = cv2.findHomography(src, dst, 0)
    assert H is not None, f"findHomography gagal {cam}/{pid}"
    reproj = apply_H(H, src)
    resid = np.hypot(*(reproj - dst).T)
    # skala lokal H per lubang (px kanonik per px foto)
    scales = []
    for (cx, cy) in src:
        p = apply_H(H, [[cx, cy], [cx + 50.0, cy]])
        scales.append(float(np.hypot(*(p[1] - p[0])) / 50.0))
    scales = np.array(scales)
    S = float(np.median(1.0 / scales))  # px foto per px kanonik
    W, Hh = int(round(CW * S)), int(round(CH * S))
    Smat = np.diag([S, S, 1.0])
    Hw = Smat @ H
    warped = cv2.warpPerspective(photo, Hw, (W, Hh), flags=cv2.INTER_LINEAR)
    mmpp = MMPP[cam]
    rows, notes = [], []
    for i, lid in enumerate(lids):
        ccx, ccy, cr = canon[lid]
        ncx, ncy, nr = ccx * S, ccy * S, cr * S
        # skala lokal warp di lubang ini (px warp per px foto)
        p = apply_H(Hw, [[float(boxes[(cam, pid, lid)]["cx"]),
                          float(boxes[(cam, pid, lid)]["cy"])],
                         [float(boxes[(cam, pid, lid)]["cx"]) + 50.0,
                          float(boxes[(cam, pid, lid)]["cy"])]])
        s_local = float(np.hypot(*(p[1] - p[0])) / 50.0)
        nsize = int(round(6.2 * nr))
        x0 = int(round(ncx - nsize / 2.0)); y0 = int(round(ncy - nsize / 2.0))
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(W, x0 + nsize), min(Hh, y0 + nsize)
        if x1c - x0c < 20 or y1c - y0c < 20:
            notes.append(f"{cam}/{pid}/{lid}: crop terpotong habis"); continue
        crop = warped[y0c:y1c, x0c:x1c]
        gray = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        mmpp_eff = mmpp / s_local
        res = measure_all_18(gray, 4.0, mmpp_eff, kernel_scale=4.0)
        gt = GT[lid]
        for m in METHODS:
            dpx = res[m]
            d = dpx * mmpp_eff / 4.0 if math.isfinite(dpx) else float("nan")
            bias = d - gt if math.isfinite(d) else float("nan")
            p = 1 if math.isfinite(bias) and abs(bias) <= tol(gt) else 0
            rows.append({"camera": cam, "photo_id": pid, "hole_id": lid,
                         "gt_mm": gt, "mode": "BICUBIC_x4_RECTIFY", "method": m,
                         "diameter_mm": "" if not math.isfinite(d) else round(d, 4),
                         "bias_mm": "" if not math.isfinite(bias) else round(bias, 4),
                         "pass": p, "scale_local": round(s_local, 4),
                         "warp_scale_S": round(S, 4)})
    hrow = {"camera": cam, "photo_id": pid, "warp_W": W, "warp_H": Hh,
            "warp_scale_S": round(S, 4),
            "reproj_mean_px": round(float(resid.mean()), 3),
            "reproj_max_px": round(float(resid.max()), 3),
            "H": json.dumps(np.round(H, 6).tolist())}
    return rows, hrow, notes

def main():
    boxes = load_boxes()
    print(f"boxes: {len(boxes)}", flush=True)
    jobs = sorted({(k[0], k[1]) for k in boxes})
    print(f"jobs foto: {len(jobs)}", flush=True)
    all_rows, hrows, all_notes = [], [], []
    with Pool(2) as pool:
        for i, (rows, hrow, notes) in enumerate(pool.imap_unordered(process_photo, jobs)):
            all_rows.extend(rows); hrows.append(hrow); all_notes.extend(notes)
            print(f"  {i+1}/{len(jobs)}", flush=True)
    all_rows.sort(key=lambda r: (r["camera"], int(r["photo_id"]), r["hole_id"], r["method"]))
    with open(OUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["camera","photo_id","hole_id","gt_mm",
                                           "mode","method","diameter_mm","bias_mm",
                                           "pass","scale_local","warp_scale_S"])
        wr.writeheader(); wr.writerows(all_rows)
    hrows.sort(key=lambda r: (r["camera"], int(r["photo_id"])))
    with open(HOUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["camera","photo_id","warp_W","warp_H",
                                           "warp_scale_S","reproj_mean_px",
                                           "reproj_max_px","H"])
        wr.writeheader(); wr.writerows(hrows)
    print(f"lapis3 -> {OUT} rows={len(all_rows)}; {HOUT}", flush=True)
    for n in all_notes:
        print("  NOTE:", n)

if __name__ == "__main__":
    main()
