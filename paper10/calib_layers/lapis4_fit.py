#!/usr/bin/env python3
"""Fit scale2 (bias = a + b*GT) per kamera — KODE FIT SAMA dengan
paper10_techniques/wu_poly/analyze.py (feats_scale 'scale2', OLS lstsq,
metrik + toleransi yang sama), dipakai untuk profil koreksi lapis 4.

Dataset yang di-fit:
  - RAW_x1 (FASE 2, factor 1 -> tuned == untuned, valid): jalur RAW app.
  - BICUBIC_x4_TUNED (FASE 4 tuned): kendaraan lapis 1/3.
  - EDSR_x4 (FASE 4 tuned): headline paper10.
Metode: MIC_PY + ZERNIKE_LS.
Untuk tiap (mode, method, camera): (a, b) full-data (semua foto) +
validasi leave-one-photo-out (held-out MAE/pass, seperti analyze.py).

Output: lapis4_scale2_fits.csv + lapis4_scale2_fits.json
"""
import json
import numpy as np
import pandas as pd

BASE = "/home/hatch/workspace"
OUT = f"{BASE}/calib_layers"
GT = {'L01': 14.23, 'L02': 15.4, 'L03': 3.4, 'L04': 6.4, 'L05': 13.26,
      'L06': 7.29, 'L07': 10.30, 'L08': 10.87, 'L09': 5.4, 'L10': 8.3,
      'L11': 12.3}

def tol(gt):
    return 0.05 if gt < 5 else (0.10 if gt <= 10 else 0.20)

def metrics(bias, gt):
    bias = np.asarray(bias, float); gt = np.asarray(gt, float)
    t = np.array([tol(g) for g in gt])
    return float(np.mean(np.abs(bias))), int((np.abs(bias) <= t).sum()), len(bias)

def feats_scale(gt):
    gt = np.asarray(gt, float)
    return np.column_stack([np.ones_like(gt), gt])

def fit_predict(Xtr, ytr, Xte):
    coef, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
    return Xte @ coef, coef

def load_all():
    f2a = pd.read_csv(f"{BASE}/exp_30nov/results/fase2_old/measurements_raw_bicubic.csv")
    f2b = pd.read_csv(f"{BASE}/exp_30nov/results/fase2_44cm/measurements_raw_bicubic_44cm.csv")
    f4 = pd.read_csv(f"{BASE}/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv")
    raw = pd.concat([f2a[f2a['mode'] == 'RAW_x1'], f2b[f2b['mode'] == 'RAW_x1']],
                    ignore_index=True)
    raw['mode'] = 'RAW_x1'
    bic = f4[f4['mode'] == 'BICUBIC_x4_TUNED'].copy()
    edsr = f4[f4['mode'] == 'EDSR_x4'].copy()
    return {'RAW_x1': raw, 'BICUBIC_x4_TUNED': bic, 'EDSR_x4': edsr}

def main():
    data = load_all()
    rows = []
    for mode, df in data.items():
        df = df[df['method'].isin(['MIC_PY', 'ZERNIKE_LS'])].copy()
        for (cam, method), g in sorted(df.groupby(['camera', 'method'])):
            g = g.sort_values(['photo_id', 'hole_id'])
            photos = sorted(g['photo_id'].unique())
            y = g['bias_mm'].values.astype(float)
            gt = g['gt_mm'].values.astype(float)
            base_mae, base_pass, n = metrics(y, gt)
            # full-data fit (nilai yang masuk profil app)
            X = feats_scale(gt)
            _, coef = fit_predict(X, y, X)
            a, b = float(coef[0]), float(coef[1])
            ins_mae, ins_pass, _ = metrics(y - X @ coef, gt)
            # leave-one-photo-out (validasi, sama seperti analyze.py)
            held_bias, held_gt = [], []
            for ph in photos:
                tr = g[g['photo_id'] != ph]; te = g[g['photo_id'] == ph]
                pred, _ = fit_predict(feats_scale(tr['gt_mm'].values),
                                      tr['bias_mm'].values.astype(float),
                                      feats_scale(te['gt_mm'].values))
                held_bias.append(te['bias_mm'].values.astype(float) - pred)
                held_gt.append(te['gt_mm'].values.astype(float))
            hb = np.concatenate(held_bias); hg = np.concatenate(held_gt)
            h_mae, h_pass, _ = metrics(hb, hg)
            rows.append(dict(mode=mode, method=method, camera=cam, n=n,
                             n_photos=len(photos), a=round(a, 6), b=round(b, 6),
                             base_mae=round(base_mae, 4), base_pass=base_pass,
                             insample_mae=round(ins_mae, 4), insample_pass=ins_pass,
                             heldout_mae=round(h_mae, 4), heldout_pass=h_pass))
            print(f"{mode:16s} {method:10s} {cam:14s} a={a:+.4f} b={b:+.4f} "
                  f"base {base_mae:.3f}/{base_pass} -> held-out {h_mae:.3f}/{h_pass}",
                  flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(f"{OUT}/lapis4_scale2_fits.csv", index=False)
    prof = {}
    for r in rows:
        prof.setdefault(r['mode'], {}).setdefault(r['method'], {})[r['camera']] = {
            'a': r['a'], 'b': r['b'], 'heldout_mae': r['heldout_mae'],
            'heldout_pass': int(r['heldout_pass']), 'n': int(r['n'])}
    json.dump(prof, open(f"{OUT}/lapis4_scale2_fits.json", "w"), indent=2)
    print(f"-> {OUT}/lapis4_scale2_fits.csv + .json")

if __name__ == "__main__":
    main()
