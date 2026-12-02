#!/usr/bin/env python3
"""Refit terpumpun untuk crop dengan radius kecil (r_init < 70 px @4x).

Bug yang diperbaiki: jendela radial tetap +/-70 px. Bila r_init < 70 px,
jendela melewati pusat lubang sampai ke sisi jauh DI LUAR lubang, jadi
profil berisi DUA tepi (top-hat), bukan satu step erf -> fit gagal
(RMSE > 25 di semua sudut). Yang kena: 720 L03 (r~22 px, 4 crop gagal
total) dan 4K L03 (r~67 px, lolos tapi jendela menyentuh pusat).

Perbaikan: half-window adaptif = min(70, max(25, 0.8*r_init)) sehingga
jendela tidak pernah melewati pusat. Untuk semua crop lain half tetap
70 -> hasil identik dengan run pertama. Script ini hanya menghitung
ulang crop yang r_init < 70 px (dari diameter ZERNIKE) dan menambal
erf_fit_results.csv -> erf_fit_results_v2.csv.
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import erf_fit as ef

BASE = os.path.expanduser("~/workspace")
OUT = os.path.join(BASE, "residual_spread/erf_edge_fit")


def fit_angles_adaptive(gray, cx, cy, r_init, use_linear=True):
    half = min(ef.HALF_WIN, max(25.0, 0.8 * r_init))
    angs = np.deg2rad(np.arange(ef.N_ANG) * 360.0 / ef.N_ANG)
    r_edges = np.full(ef.N_ANG, np.nan)
    sigmas = np.full(ef.N_ANG, np.nan)
    rmses = np.full(ef.N_ANG, np.nan)
    profs = []
    rs_ref = None
    for k, th in enumerate(angs):
        rs = np.arange(r_init - half, r_init + half + 1e-9, ef.STEP)
        xs = (cx + rs * np.cos(th)).astype(np.float32).reshape(1, -1)
        ys = (cy + rs * np.sin(th)).astype(np.float32).reshape(1, -1)
        v = cv2.remap(gray, xs, ys, cv2.INTER_LINEAR)[0].astype(float)
        profs.append(v)
        if rs_ref is None:
            rs_ref = rs
        f = ef.fit_profile(rs, v, r_init, use_linear)
        if f is not None:
            r_edges[k], sigmas[k], rmses[k] = f
    mean_v = np.mean(np.array(profs), axis=0)
    return r_edges, sigmas, rmses, rs_ref, mean_v


def work_adaptive(crop):
    import battery
    cam, photo_id, hole = crop["camera"], crop["photo_id"], crop["hole_id"]
    fname = crop["fname"]
    gt = ef.GT[hole]
    mmpp = ef.MMPP[cam]
    row = {"camera": cam, "photo_id": photo_id, "hole_id": hole, "gt_mm": gt,
           "d_erf_mm": "", "d_erf_plain_mm": "", "d_erf_kasa_mm": "",
           "d_erf_mean_mm": "", "n_valid_rays": 0, "sd_ray_px": "",
           "med_sigma_px": "", "med_rmse": "", "status": "fail"}
    gray = cv2.imread(os.path.join(ef.SR_EDSR, fname), cv2.IMREAD_GRAYSCALE)
    holes = battery.segment_crop(gray, 0, scale=float(ef.FACTOR))
    h = max(holes, key=lambda x: x["area"])
    cx0, cy0, rk = battery.kasa(h["contour"])
    if not np.isfinite(rk) or rk <= 0:
        cx0, cy0, rk = h["cx"], h["cy"], h["r"]
    r1, _, _, rs_ref, mean_v = fit_angles_adaptive(gray, cx0, cy0, rk, True)
    ok1 = np.isfinite(r1)
    fm = ef.fit_profile(rs_ref, mean_v, rk, True)
    d_mean = 2 * fm[0] * mmpp / ef.FACTOR if fm is not None else np.nan
    if ok1.sum() < ef.MIN_VALID:
        row["status"] = "fail_few_valid_rays_adaptive"
        return row
    angs = np.deg2rad(np.arange(ef.N_ANG) * 360.0 / ef.N_ANG)
    pts = np.column_stack([cx0 + r1[ok1] * np.cos(angs[ok1]),
                           cy0 + r1[ok1] * np.sin(angs[ok1])])
    try:
        cx2, cy2, rk2 = battery.kasa(pts)
        if not np.isfinite(rk2) or rk2 <= 0 or np.hypot(cx2 - cx0, cy2 - cy0) > 20:
            cx2, cy2, rk2 = cx0, cy0, float(np.nanmedian(r1))
    except Exception:
        cx2, cy2, rk2 = cx0, cy0, float(np.nanmedian(r1))
    r2, s2, e2, rs2, mean_v2 = fit_angles_adaptive(gray, cx2, cy2, rk2, True)
    ok2 = np.isfinite(r2)
    r2p, _, _, _, _ = fit_angles_adaptive(gray, cx2, cy2, rk2, False)
    ok2p = np.isfinite(r2p)
    fm2 = ef.fit_profile(rs2, mean_v2, rk2, True)
    d_mean2 = 2 * fm2[0] * mmpp / ef.FACTOR if fm2 is not None else np.nan
    if ok2.sum() < ef.MIN_VALID:
        row["status"] = "fail_few_valid_rays_p2_adaptive"
        return row
    ex2 = cx2 + r2[ok2] * np.cos(angs[ok2])
    ey2 = cy2 + r2[ok2] * np.sin(angs[ok2])
    try:
        _, _, rkasa2 = battery.kasa(np.column_stack([ex2, ey2]))
    except Exception:
        rkasa2 = np.nan
    med_r = float(np.nanmedian(r2))
    med_rp = float(np.nanmedian(r2p)) if ok2p.sum() >= ef.MIN_VALID else np.nan
    row.update(
        d_erf_mm=round(2 * med_r * mmpp / ef.FACTOR, 4),
        d_erf_plain_mm=(round(2 * med_rp * mmpp / ef.FACTOR, 4)
                        if np.isfinite(med_rp) else ""),
        d_erf_kasa_mm=(round(2 * float(rkasa2) * mmpp / ef.FACTOR, 4)
                       if np.isfinite(rkasa2) else ""),
        d_erf_mean_mm=(round(float(d_mean2), 4)
                       if np.isfinite(d_mean2) else ""),
        n_valid_rays=int(ok2.sum()),
        sd_ray_px=round(float(np.nanstd(r2)), 3),
        med_sigma_px=round(float(np.nanmedian(s2)), 3),
        med_rmse=round(float(np.nanmedian(e2)), 3),
        status="ok_adaptive_window")
    return row


def main():
    res = pd.read_csv(os.path.join(OUT, "erf_fit_results.csv"))
    f4 = pd.read_csv(f"{BASE}/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv")
    z = f4[(f4["mode"] == "EDSR_x4") & (f4["method"] == "ZERNIKE_LS")][
        ["camera", "photo_id", "hole_id", "diameter_mm"]]
    m = res.merge(z, on=["camera", "photo_id", "hole_id"], how="left")
    # r_init @4x = d_mm/2/mmpp*4
    mmpp = m["camera"].map(ef.MMPP)
    m["r_init_px"] = m["diameter_mm"] / 2.0 / mmpp * 4.0
    small = m[m["r_init_px"] < 70]
    print(f"crop dengan r_init<70 px: {len(small)}")
    print(small[["camera", "photo_id", "hole_id", "r_init_px", "status"]]
          .to_string(index=False))
    crops = ef.list_crops()
    def _norm(pid):
        s = str(pid)
        return str(int(s)) if s.isdigit() else s
    by_key = {(c["camera"], _norm(c["photo_id"]), c["hole_id"]): c
              for c in crops}
    patched = 0
    for _, s in small.iterrows():
        c = by_key[(s["camera"], _norm(s["photo_id"]), s["hole_id"])]
        row = work_adaptive(c)
        print(s["camera"], s["photo_id"], s["hole_id"],
              "->", row["status"], "d_erf=", row["d_erf_mm"],
              "n_valid=", row["n_valid_rays"], flush=True)
        mask = ((res["camera"] == s["camera"])
                & (res["photo_id"] == int(s["photo_id"]))
                & (res["hole_id"] == s["hole_id"]))
        for k, v in row.items():
            if k in ("camera", "photo_id", "hole_id", "gt_mm"):
                continue
            res.loc[mask, k] = v
        patched += 1
    res.to_csv(os.path.join(OUT, "erf_fit_results_v2.csv"), index=False)
    print(f"patched {patched} crops -> erf_fit_results_v2.csv")


if __name__ == "__main__":
    main()
