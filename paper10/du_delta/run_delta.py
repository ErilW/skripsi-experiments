#!/usr/bin/env python3
"""BAGIAN B — delta_adjust (Du 2026 kontribusi 2), CSV-level.

Ambil diameter ZERNIKE_LS dari measurements_sr_tuned.csv (mode EDSR_x4
dan BICUBIC_x4_TUNED), terapkan d' = d x (1+delta), skor MAE/pass lawan GT.

PEMETAAN (eksplisit, analogi bukan implementasi identik):
  Du: r_combined = r_Z31 x (1 + delta_adjust), delta_adjust = fine-tune
  multiplikatif pada radius subpixel Zernike orde-3/1 (Z31).
  Kita: ZERNIKE_LS = diameter dari titik subpixel Zernike (patch N=5
  default, stride 2, atas kontur Otsu) + kasa LSQ. Menerapkan (1+delta)
  pada DIAMETER ini adalah analog multiplikatif yang sama bentuknya,
  bukan implementasi Du yang identik (Du memakai radius Z31 langsung).

Tuning held-out: leave-one-photo-out per kamera (rotasi). Kamera 4 foto:
fit delta di 3 foto, uji di foto ke-4. X3 (2 foto): fit 1, uji 1.
Varian: delta global (fit lintas semua kamera) vs delta per kamera.
Grid kasar -0.05..+0.05 langkah 0.001, lalu perhalus +-0.002 langkah 0.0001
di sekitar optimum. MAE dihitung hanya atas baris valid (diameter terisi);
pass memakai toleransi GT yang sama (GT<5: 0.05; 5-10: 0.1; >10: 0.2).
"""
import csv
import math
import os
import sys

CSV_IN = os.path.expanduser(
    "~/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv")
OUTDIR = os.path.expanduser("~/workspace/paper10_techniques/du_delta")
os.makedirs(OUTDIR, exist_ok=True)

MODES = ["EDSR_x4", "BICUBIC_x4_TUNED"]
METHOD = "ZERNIKE_LS"


def tol(gt):
    if gt < 5:
        return 0.05
    if gt < 10:
        return 0.1
    return 0.2


def load():
    rows = []
    with open(CSV_IN, newline="") as f:
        for r in csv.DictReader(f):
            if r["mode"] not in MODES or r["method"] != METHOD:
                continue
            if r["diameter_mm"] == "":
                continue
            rows.append({"camera": r["camera"], "photo_id": r["photo_id"],
                         "hole_id": r["hole_id"], "gt_mm": float(r["gt_mm"]),
                         "mode": r["mode"], "diameter_mm": float(r["diameter_mm"])})
    return rows


def score(rows, delta):
    """(n, mae, mean_bias, passes, n_total) untuk d' = d*(1+delta)."""
    n = 0
    abs_sum = 0.0
    bias_sum = 0.0
    passes = 0
    for r in rows:
        d = r["diameter_mm"] * (1 + delta)
        b = d - r["gt_mm"]
        abs_sum += abs(b)
        bias_sum += b
        n += 1
        if abs(b) <= tol(r["gt_mm"]):
            passes += 1
    if n == 0:
        return 0, float("nan"), float("nan"), 0
    return n, abs_sum / n, bias_sum / n, passes


def best_delta(rows):
    """Grid kasar lalu halus; kembalikan (delta, mae, mean_bias, passes, n).
    Kriteria: MAE terkecil; seri (selisih < 1e-9) -> |delta| terkecil."""
    def search(lo, hi, step):
        best = None
        d = lo
        while d <= hi + 1e-12:
            n, mae, mb, p = score(rows, d)
            cand = (mae, abs(d), d, mb, p, n)
            if best is None or cand[0] < best[0] - 1e-9 or (
                    abs(cand[0] - best[0]) <= 1e-9 and cand[1] < best[1]):
                best = cand
            d += step
        return best
    coarse = search(-0.05, 0.05, 0.001)
    fine = search(coarse[2] - 0.002, coarse[2] + 0.002, 0.0001)
    mae, _ad, d, mb, p, n = fine
    return d, mae, mb, p, n


def flips(rows, delta):
    """Lubang yang gagal di delta=0 tapi lolos di delta (fail->pass),
    dan sebaliknya (pass->fail). Return (list_fp, list_pf) berisi
    (camera, photo_id, hole_id, gt, d0, d1)."""
    fp, pf = [], []
    for r in rows:
        b0 = r["diameter_mm"] - r["gt_mm"]
        b1 = r["diameter_mm"] * (1 + delta) - r["gt_mm"]
        p0 = abs(b0) <= tol(r["gt_mm"])
        p1 = abs(b1) <= tol(r["gt_mm"])
        if not p0 and p1:
            fp.append((r["camera"], r["photo_id"], r["hole_id"], r["gt_mm"],
                       round(r["diameter_mm"], 4),
                       round(r["diameter_mm"] * (1 + delta), 4)))
        elif p0 and not p1:
            pf.append((r["camera"], r["photo_id"], r["hole_id"], r["gt_mm"],
                       round(r["diameter_mm"], 4),
                       round(r["diameter_mm"] * (1 + delta), 4)))
    return fp, pf


def main():
    rows = load()
    print(f"rows ZERNIKE_LS valid: {len(rows)}", flush=True)
    cams = sorted({r["camera"] for r in rows})
    photos = {c: sorted({r["photo_id"] for r in rows if r["camera"] == c})
              for c in cams}
    out_rows = []

    for mode in MODES:
        mrows = [r for r in rows if r["mode"] == mode]
        # --- in-sample: delta=0 baseline, delta global, delta per kamera
        n0, mae0, mb0, p0 = score(mrows, 0.0)
        dg, maeg, mbg, pg, ng = best_delta(mrows)
        out_rows.append({"mode": mode, "scope": "GLOBAL", "camera": "ALL",
                         "fit": "in-sample", "delta": round(dg, 4),
                         "mae": round(maeg, 4), "mean_bias": round(mbg, 4),
                         "passes": pg, "n": ng,
                         "mae_delta0": round(mae0, 4), "passes_delta0": p0})
        for c in cams:
            crows = [r for r in mrows if r["camera"] == c]
            n0c, mae0c, mb0c, p0c = score(crows, 0.0)
            dc, maec, mbc, pc, nc = best_delta(crows)
            out_rows.append({"mode": mode, "scope": "PER_CAMERA", "camera": c,
                             "fit": "in-sample", "delta": round(dc, 4),
                             "mae": round(maec, 4), "mean_bias": round(mbc, 4),
                             "passes": pc, "n": nc,
                             "mae_delta0": round(mae0c, 4), "passes_delta0": p0c})
        # --- held-out: leave-one-photo-out
        # global delta: fit di semua kamera, foto != fold
        for fold_idx in range(4):
            test = [r for r in mrows
                    if photos[r["camera"]].index(r["photo_id"]) == fold_idx
                    and fold_idx < len(photos[r["camera"]])]
            train = [r for r in mrows if r not in test]
            if not test or not train:
                continue
            dg, _, _, _, _ = best_delta(train)
            n, mae, mb, p = score(test, dg)
            n0t, mae0t, mb0t, p0t = score(test, 0.0)
            out_rows.append({"mode": mode, "scope": "GLOBAL", "camera": "ALL",
                             "fit": f"heldout-fold{fold_idx}", "delta": round(dg, 4),
                             "mae": round(mae, 4), "mean_bias": round(mb, 4),
                             "passes": p, "n": n,
                             "mae_delta0": round(mae0t, 4), "passes_delta0": p0t})
        # per-camera delta held-out
        for c in cams:
            crows = [r for r in mrows if r["camera"] == c]
            for fold_idx, ph in enumerate(photos[c]):
                test = [r for r in crows if r["photo_id"] == ph]
                train = [r for r in crows if r["photo_id"] != ph]
                dc, _, _, _, _ = best_delta(train)
                n, mae, mb, p = score(test, dc)
                n0t, mae0t, mb0t, p0t = score(test, 0.0)
                out_rows.append({"mode": mode, "scope": "PER_CAMERA", "camera": c,
                                 "fit": f"heldout-{ph}", "delta": round(dc, 4),
                                 "mae": round(mae, 4), "mean_bias": round(mb, 4),
                                 "passes": p, "n": n,
                                 "mae_delta0": round(mae0t, 4),
                                 "passes_delta0": p0t})
        # --- flips: in-sample delta terbaik (global & per kamera).
        # Ditulis lengkap ke laporan oleh analyze_delta.py; di sini
        # catat ringkas ke stdout dengan delta in-sample yang benar.
        dg_insample, _, _, _, _ = best_delta(mrows)
        fp, pf = flips(mrows, dg_insample)
        print(f"{mode} GLOBAL delta={dg_insample:.4f}: fail->pass {len(fp)}, "
              f"pass->fail {len(pf)}", flush=True)

    fields = ["mode", "scope", "camera", "fit", "delta", "mae", "mean_bias",
              "passes", "n", "mae_delta0", "passes_delta0"]
    with open(os.path.join(OUTDIR, "delta_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    print("wrote delta_results.csv", flush=True)


if __name__ == "__main__":
    main()
