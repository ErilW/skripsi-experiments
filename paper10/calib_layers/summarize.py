#!/usr/bin/env python3
"""Ringkasan per kamera untuk satu file hasil ukur calib_layers.

Bandingkan vs baseline BICUBIC_x4_TUNED dari paper10_techniques/baseline.csv
(mode yang sama kendaraannya: BICUBIC — EDSR .pth diblokir di VM).
Keluaran: tabel per kamera (Bias/MAE/SD/MaxAE/pass) per metode + daftar
flip fail->pass / pass->fail per lubang-foto. Dipakai untuk lapis 1 & 3.
"""
import csv, math, statistics, sys
import pandas as pd

BASELINE = "/home/hatch/workspace/paper10_techniques/baseline.csv"

def tol(gt):
    return 0.05 if gt < 5 else (0.10 if gt <= 10 else 0.20)

def summ(path, modes):
    df = pd.read_csv(path)
    base = pd.read_csv(BASELINE)
    base = base[(base['mode'] == 'BICUBIC_x4_TUNED')]
    bkey = {}
    for _, r in base.iterrows():
        bkey[(r['camera'], r['method'])] = r
    print(f"\n### {path}")
    for mode in modes:
        d = df[df['mode'] == mode]
        if d.empty:
            print(f"  mode {mode}: TIDAK ADA BARIS"); continue
        print(f"\n  mode={mode}")
        tot_b = tot_n = 0
        for (cam, method), g in sorted(d.groupby(['camera', 'method'])):
            g = g[g['bias_mm'].notna()]
            biases = g['bias_mm'].values.astype(float)
            mae = float(abs(biases).mean())
            bias = float(biases.mean())
            sd = float(statistics.stdev(biases)) if len(biases) > 1 else 0.0
            mx = float(abs(biases).max())
            n = len(biases)
            passes = int(((abs(biases)) <= [tol(v) for v in g['gt_mm'].values]).sum())
            bk = bkey.get((cam, method))
            bs = (f"baseline MAE {bk['mae']:.3f} pass {int(bk['passes'])}/{int(bk['n'])}"
                  if bk is not None else "baseline ?")
            print(f"    {cam:14s} {method:10s} n={n:3d} Bias {bias:+.3f} MAE {mae:.3f} "
                  f"SD {sd:.3f} MaxAE {mx:.3f} pass {passes}/{n} | {bs}")
            tot_n += n
        # flips vs baseline per lubang-foto (pakai baseline.csv per-baris? baseline.csv
        # hanya agregat -> bandingkan lawan measurements_sr_tuned.csv BICUBIC)
        print(f"    total baris terukur: {tot_n}")

def flips(path, mode, base_csv="/home/hatch/workspace/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv"):
    df = pd.read_csv(path)
    d = df[df['mode'] == mode]
    base = pd.read_csv(base_csv)
    base = base[(base['mode'] == 'BICUBIC_x4_TUNED') & (base['method'].isin(['MIC_PY', 'ZERNIKE_LS']))]
    bmap = {(r['camera'], str(r['photo_id']), r['hole_id'], r['method']): int(r['pass'])
            for _, r in base.iterrows()}
    f2p, p2f = [], []
    for _, r in d.iterrows():
        k = (r['camera'], str(r['photo_id']), r['hole_id'], r['method'])
        bp = bmap.get(k)
        if bp is None:
            continue
        if bp == 0 and int(r['pass']) == 1:
            f2p.append((r['camera'], r['photo_id'], r['hole_id'], r['method'], r['bias_mm']))
        elif bp == 1 and int(r['pass']) == 0:
            p2f.append((r['camera'], r['photo_id'], r['hole_id'], r['method'], r['bias_mm']))
    print(f"\n  FLIPS {mode}: fail->pass {len(f2p)} | pass->fail {len(p2f)}")
    for f in f2p:
        print(f"    FAIL->PASS {f[0]} foto {f[1]} {f[2]} {f[3]} bias {f[4]:+.4f}")
    for f in p2f:
        print(f"    PASS->FAIL {f[0]} foto {f[1]} {f[2]} {f[3]} bias {f[4]:+.4f}")
    return f2p, p2f

if __name__ == "__main__":
    path = sys.argv[1]
    modes = sys.argv[2:]
    summ(path, modes)
    for m in modes:
        flips(path, m)
