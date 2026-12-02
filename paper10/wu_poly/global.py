"""Varian GLOBAL: satu polinomial kubik (9 suku Wu, tanpa intersep) dipakai bersama
untuk semua kamera + satu intersep (offset) per kamera (8 dummy kamera).
LOFO selaras: fold k = foto ke-k tiap kamera ditahan (X3 hanya 2 foto -> 2 fold).
Bandingkan held-out per kamera vs model per-kamera dan vs mean-only per kamera.
"""
import json
import numpy as np
import pandas as pd

BASE = "/home/hatch/workspace"
MEAS = f"{BASE}/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv"
REG = f"{BASE}/claim_audit_29nov_v2/registration_PLATE_F6D7492A_GT_fixed.json"
OUT = f"{BASE}/paper10_techniques/wu_poly"

def tol(gt):
    return 0.05 if gt < 5 else (0.10 if gt <= 10 else 0.20)

def metrics(bias, gt):
    bias = np.asarray(bias, float); gt = np.asarray(gt, float)
    t = np.array([tol(g) for g in gt])
    return float(np.mean(np.abs(bias))), int((np.abs(bias) <= t).sum()), len(bias)

reg = json.load(open(REG))
W, H = reg['canonical_size']
pos = {h['gt_l_id']: ((h['center'][0]-W/2)/(W/2), (h['center'][1]-H/2)/(H/2))
       for h in reg['holes']}

df = pd.read_csv(MEAS)
df = df[(df['mode'] == 'EDSR_x4') & (df['method'].isin(['MIC_PY', 'ZERNIKE_LS']))].copy()
df['u'] = df['hole_id'].map(lambda h: pos[h][0])
df['v'] = df['hole_id'].map(lambda h: pos[h][1])
cams = sorted(df['camera'].unique())
cam_idx = {c: i for i, c in enumerate(cams)}

def design(d, shared='poly9'):
    u, v = d['u'].values, d['v'].values
    poly = np.column_stack([u**3, v**3, u*v**2, u**2*v, u**2, v**2, u*v, u, v])
    dum = np.zeros((len(d), len(cams)))
    for i, c in enumerate(d['camera'].values):
        dum[i, cam_idx[c]] = 1.0
    return np.hstack([poly, dum])   # 9 + 8 = 17 param, tanpa intersep global

def design_cammean(d):
    # kontrol global: hanya offset per kamera (8 param)
    dum = np.zeros((len(d), len(cams)))
    for i, c in enumerate(d['camera'].values):
        dum[i, cam_idx[c]] = 1.0
    return dum

rows = []
for method in ['MIC_PY', 'ZERNIKE_LS']:
    g = df[df['method'] == method].copy()
    # fold k: foto ke-k tiap kamera (diurutkan); X3 punya 2 foto -> fold 0,1 saja
    photo_lists = {c: sorted(g[g['camera'] == c]['photo_id'].unique()) for c in cams}
    for k in range(4):
        te_mask = g.apply(lambda r: photo_lists[r['camera']][k] == r['photo_id']
                          if k < len(photo_lists[r['camera']]) else False, axis=1)
        tr, te = g[~te_mask], g[te_mask]
        if len(te) == 0:
            continue
        for name, des in [('global_poly9_camoffset', design), ('global_cammean_only', design_cammean)]:
            Xtr, Xte = des(tr), des(te)
            coef, *_ = np.linalg.lstsq(Xtr, tr['bias_mm'].values, rcond=None)
            te = te.copy()
            te['corr'] = te['bias_mm'].values - Xte @ coef
            for cam, gg in te.groupby('camera'):
                mae, ps, n = metrics(gg['corr'].values, gg['gt_mm'].values)
                bmae, bps, _ = metrics(gg['bias_mm'].values, gg['gt_mm'].values)
                rows.append(dict(method=method, fold=k, variant=name, camera=cam,
                                 n=n, base_mae=round(bmae, 4), base_pass=bps,
                                 heldout_mae=round(mae, 4), heldout_pass=ps))
res = pd.DataFrame(rows)
agg = (res.groupby(['method', 'variant', 'camera'])
       .agg(n=('n', 'sum'),
            base_mae=('base_mae', lambda s: round(float(np.average(s, weights=res.loc[s.index, 'n'])), 4)),
            base_pass=('base_pass', 'sum'),
            heldout_mae=('heldout_mae', lambda s: round(float(np.average(s, weights=res.loc[s.index, 'n'])), 4)),
            heldout_pass=('heldout_pass', 'sum'))
       .reset_index())
agg.to_csv(f"{OUT}/wu_poly_global.csv", index=False)
res.to_csv(f"{OUT}/wu_poly_global_folds.csv", index=False)
print(agg.to_string())
print("\nTrain sizes: global fit per fold uses 242 rows (7x33 + 11 X3), 17 params, dof 225.")
