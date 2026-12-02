#!/usr/bin/env python3
"""Workstream 3 — LANGKAH 1: estimasi medan iluminasi (flat-field) per foto.

Sumber data: 30 foto utuh (common.PHOTOS) + boxes.csv (pusat + box crop).
TIDAK ada frame kosong (foto tanpa plat), jadi medan diestimasi dari foto
yang sama dengan dua penaksir independen:

  E1 (primer): kecerahan pusat lubang. Tiap lubang adalah jendela ke
     backlight: mean intensitas dalam cakram r=0,3*R di pusat lubang
     = iluminasi lokal x transmisi. 11 sampel per foto, tersebar di plat.
     Fit polinomial orde-2 (6 parameter) pada koordinat ternormalisasi.
     Kelebihan: sampel TEPAT di lokasi lubang (tanpa ekstrapolasi).
     Kelemahan: hanya 11 titik; bila backlight jenuh (klip 255) maka
     sampel ~konstan dan medan tak terukur (dilaporkan sebagai jenuh).
  E2 (cek silang): piksel terang di LUAR plat (panel backlight yang
     tidak tertutup plat). Citra di-downsample, ambang Otsu, median
     per sel grid di luar bbox plat, fit polinomial orde-2 yang sama.
     Kelebihan: ratusan sel. Kelemahan: ekstrapolasi ke interior plat;
     bila jenuh, nilai terklip dan fit tidak bermakna.

Medan mencakup gabungan: ketidakseragaman backlight + vignetting lensa
+ shading sensor — ketiganya multiplikatif dan semuanya dikoreksi oleh
pembagian yang sama, jadi tidak perlu dipisah.

Output:
  illumination_per_photo.csv — metrik keseragaman per foto
  illumination_fields.json   — koefisien poli per foto + normalisasi,
                               dipakai langkah 2 (koreksi crop)
  illumination_per_hole.csv  — kecerahan pusat lubang E1 per foto/lubang
"""
import csv, json, math, os, sys
import cv2
import numpy as np

sys.path.insert(0, "/home/hatch/workspace/calib_layers")
from common import WS, GT, MMPP, PHOTOS, photo_path

OUTDIR = "/home/hatch/workspace/residual_spread/flatfield"
os.makedirs(OUTDIR, exist_ok=True)

FEATS = ["1", "u", "v", "u2", "uv", "v2"]

def design(u, v):
    return np.column_stack([np.ones_like(u), u, v, u*u, u*v, v*v])

def fit_poly(u, v, y):
    X = design(np.asarray(u, float), np.asarray(v, float))
    coef, *_ = np.linalg.lstsq(X, np.asarray(y, float), rcond=None)
    return coef

def eval_poly(coef, u, v):
    X = design(np.asarray(u, float), np.asarray(v, float))
    return X @ coef

def load_boxes():
    boxes = {}
    with open("/home/hatch/workspace/calib_layers/boxes.csv", newline="") as f:
        for r in csv.DictReader(f):
            boxes[(r["camera"], r["photo_id"], r["hole_id"])] = r
    return boxes

def plate_bbox(cam, pid, boxes):
    """Bbox plat (perkiraan): bbox pusat lubang diperluas 25% tiap sisi."""
    cxs, cys, rs = [], [], []
    mmpp = MMPP[cam]
    for lid in GT:
        b = boxes.get((cam, pid, lid))
        if b is None:
            continue
        cxs.append(float(b["cx"])); cys.append(float(b["cy"]))
        rs.append((GT[lid] / 2) / mmpp)
    x0, x1 = min(cxs), max(cxs); y0, y1 = min(cys), max(cys)
    mx = 0.25 * (x1 - x0); my = 0.25 * (y1 - y0)
    return (x0 - mx, y0 - my, x1 + mx, y1 + my)

def main():
    boxes = load_boxes()
    per_photo, per_hole, fields = [], [], {}
    for cam in sorted(PHOTOS):
        for pid in sorted(PHOTOS[cam], key=lambda p: int(p) if p.isdigit() else p):
            path = photo_path(cam, pid)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            assert img is not None, f"foto tidak terbaca {path}"
            H, W = img.shape
            mmpp = MMPP[cam]
            # ---- E1: kecerahan pusat lubang ----
            us, vs, ys, hole_rows = [], [], [], []
            for lid in sorted(GT, key=lambda h: int(h[1:])):
                b = boxes.get((cam, pid, lid))
                if b is None:
                    continue
                cx, cy = float(b["cx"]), float(b["cy"])
                R = (GT[lid] / 2) / mmpp
                r = int(max(3, round(0.3 * R)))
                x0, x1 = int(cx - r), int(cx + r + 1)
                y0, y1 = int(cy - r), int(cy + r + 1)
                patch = img[y0:y1, x0:x1].astype(np.float64)
                yy, xx = np.ogrid[y0:y1, x0:x1]
                m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
                val = float(patch[m].mean())
                us.append((cx - W / 2) / (W / 2)); vs.append((cy - H / 2) / (H / 2))
                ys.append(val)
                hole_rows.append({"camera": cam, "photo_id": pid, "hole_id": lid,
                                  "gt_mm": GT[lid], "cx": cx, "cy": cy,
                                  "hole_brightness": round(val, 2)})
            us = np.array(us); vs = np.array(vs); ys = np.array(ys)
            coef1 = fit_poly(us, vs, ys)
            fit1 = eval_poly(coef1, us, vs)
            resid = ys - fit1
            ss_tot = float(((ys - ys.mean()) ** 2).sum())
            r2_1 = 1.0 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")
            # medan di atas grid bbox plat (41x41) -> metrik keseragaman
            pb = plate_bbox(cam, pid, boxes)
            gx = np.linspace(pb[0], pb[2], 41); gy = np.linspace(pb[1], pb[3], 41)
            GX, GY = np.meshgrid(gx, gy)
            gu = (GX - W / 2) / (W / 2); gv = (GY - H / 2) / (H / 2)
            Fgrid = eval_poly(coef1, gu.ravel(), gv.ravel()).reshape(GX.shape)
            fmean = float(Fgrid.mean())
            # variasi intra-lubang: (max-min)/mean medan dalam cakram r=R
            intra = []
            for lid, (uu, vv) in zip(sorted(GT, key=lambda h: int(h[1:])), zip(us, vs)):
                b = boxes[(cam, pid, lid)]
                cx, cy = float(b["cx"]), float(b["cy"])
                R = (GT[lid] / 2) / mmpp
                angs = np.linspace(0, 2 * np.pi, 25)
                ring_u = ((cx + R * np.cos(angs)) - W / 2) / (W / 2)
                ring_v = ((cy + R * np.sin(angs)) - H / 2) / (H / 2)
                vals = eval_poly(coef1, ring_u, ring_v)
                intra.append(float((vals.max() - vals.min()) / vals.mean() * 100))
            # ---- E2: latar terang di luar plat ----
            scale = min(1.0, 1200.0 / max(H, W))
            small = cv2.resize(img, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
            otsu_t, _ = cv2.threshold(small, 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            sh, sw = small.shape
            ncy, ncx = 12, 20
            cell_u, cell_v, cell_y = [], [], []
            sat_frac = float((small[small > otsu_t] >= 250).mean()) if (small > otsu_t).any() else float("nan")
            for iy in range(ncy):
                for ix in range(ncx):
                    y0s, y1s = iy * sh // ncy, (iy + 1) * sh // ncy
                    x0s, x1s = ix * sw // ncx, (ix + 1) * sw // ncx
                    ccx = (x0s + x1s) / 2 / scale; ccy = (y0s + y1s) / 2 / scale
                    if pb[0] <= ccx <= pb[2] and pb[1] <= ccy <= pb[3]:
                        continue  # di dalam bbox plat
                    cell = small[y0s:y1s, x0s:x1s]
                    bright = cell[cell > otsu_t]
                    if bright.size < 0.3 * cell.size:
                        continue
                    cell_u.append((ccx - W / 2) / (W / 2))
                    cell_v.append((ccy - H / 2) / (H / 2))
                    cell_y.append(float(np.median(bright)))
            e2 = {}
            if len(cell_y) >= 12:
                c2 = fit_poly(np.array(cell_u), np.array(cell_v), np.array(cell_y))
                f2_holes = eval_poly(c2, us, vs)
                e2 = {"n_cells": len(cell_y), "otsu": round(float(otsu_t), 1),
                      "cell_bright_mean": round(float(np.mean(cell_y)), 1),
                      "cell_bright_std_pct": round(float(np.std(cell_y) / np.mean(cell_y) * 100), 2),
                      "corr_E1_E2_at_holes": round(float(np.corrcoef(ys, f2_holes)[0, 1]), 3),
                      "mean_abs_diff_E1_E2_pct": round(float(np.mean(np.abs(f2_holes - ys) / ys) * 100), 2),
                      "field_range_pct_E2": round(float((eval_poly(c2, gu.ravel(), gv.ravel()).max()
                        - eval_poly(c2, gu.ravel(), gv.ravel()).min()) / np.mean(cell_y) * 100), 2)}
            else:
                e2 = {"n_cells": len(cell_y), "otsu": round(float(otsu_t), 1),
                      "cell_bright_mean": None, "cell_bright_std_pct": None,
                      "corr_E1_E2_at_holes": None, "mean_abs_diff_E1_E2_pct": None,
                      "field_range_pct_E2": None}
            row = {"camera": cam, "photo_id": pid, "W": W, "H": H,
                   "hole_bright_mean": round(float(ys.mean()), 1),
                   "hole_bright_std_pct": round(float(ys.std() / ys.mean() * 100), 2),
                   "hole_bright_range_pct": round(float((ys.max() - ys.min()) / ys.mean() * 100), 2),
                   "hole_bright_min": round(float(ys.min()), 1),
                   "hole_bright_max": round(float(ys.max()), 1),
                   "saturated_holes": int((ys >= 254.5).sum()),
                   "E1_R2": round(float(r2_1), 3) if math.isfinite(r2_1) else None,
                   "E1_resid_std": round(float(resid.std()), 2),
                   "E1_field_mean_plate": round(fmean, 1),
                   "E1_field_std_pct_plate": round(float(Fgrid.std() / fmean * 100), 2),
                   "E1_field_p95_p5_pct_plate": round(float((np.percentile(Fgrid, 95) - np.percentile(Fgrid, 5)) / fmean * 100), 2),
                   "E1_field_range_pct_plate": round(float((Fgrid.max() - Fgrid.min()) / fmean * 100), 2),
                   "E1_intra_hole_range_pct_mean": round(float(np.mean(intra)), 2),
                   "E1_intra_hole_range_pct_max": round(float(np.max(intra)), 2),
                   "E1_coef": [round(float(c), 4) for c in coef1],
                   "sat_frac_bright_ge250": round(sat_frac, 3) if math.isfinite(sat_frac) else None,
                   **{f"E2_{k}": v for k, v in e2.items()}}
            per_photo.append(row)
            per_hole.extend(hole_rows)
            fields[f"{cam}/{pid}"] = {"W": W, "H": H, "coef": [float(c) for c in coef1],
                                      "norm_mean_plate": fmean,
                                      "plate_bbox": [float(v) for v in pb]}
            print(f"{cam:14s} {pid}: hole_bright {ys.mean():.0f}±{ys.std()/ys.mean()*100:.1f}% "
                  f"range {(ys.max()-ys.min())/ys.mean()*100:.1f}% | E1 R2={r2_1:.2f} "
                  f"field range plate {(Fgrid.max()-Fgrid.min())/fmean*100:.1f}% "
                  f"intra-hole {np.mean(intra):.2f}% | E2 cells={e2['n_cells']} "
                  f"corr={e2.get('corr_E1_E2_at_holes')}", flush=True)
    with open(f"{OUTDIR}/illumination_per_photo.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(per_photo[0].keys()))
        wr.writeheader(); wr.writerows(per_photo)
    with open(f"{OUTDIR}/illumination_per_hole.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(per_hole[0].keys()))
        wr.writeheader(); wr.writerows(per_hole)
    json.dump(fields, open(f"{OUTDIR}/illumination_fields.json", "w"), indent=2)
    print(f"-> {OUTDIR}/illumination_per_photo.csv ({len(per_photo)} foto), "
          f"illumination_per_hole.csv ({len(per_hole)}), illumination_fields.json")

if __name__ == "__main__":
    main()
