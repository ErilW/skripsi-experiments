"""Wu 2026 error-compensation test (ADAPTATION, not literal Wu).
Wu Eq.12-13: dx,dy = cubic bivariate poly in image (x,y), 9 terms, no intercept,
least squares; Wu also re-expresses it in a Chebyshev basis (Eq.19) for stability.
Here: residual diameter bias_mm is modelled as the same 9-term cubic in
plate-relative position (u,v) = canonical F6D7492A centre, normalised to [-1,1].
Wu corrects edge-point positions BEFORE circle fitting; this test corrects the
diameter residual AFTER measurement. That is an adaptation - see report.
No .pth loaded, CPU only, read-only on skripsi-clean / exp_30nov.
Tolerance: GT<5 -> +-0.05; 5<=GT<=10 -> +-0.10; GT>10 -> +-0.20 (reproduces
baseline.csv pass counts 16/16 and the 'pass' column of the CSV, 99.99%).
"""
import json, math
import numpy as np
import pandas as pd
from scipy import stats

BASE = "/home/hatch/workspace"
MEAS = f"{BASE}/exp_30nov/results/fase4_measure/measurements_sr_tuned.csv"
REG = f"{BASE}/claim_audit_29nov_v2/registration_PLATE_F6D7492A_GT_fixed.json"
OUT = f"{BASE}/paper10_techniques/wu_poly"
GT = {'L01':14.23,'L02':15.4,'L03':3.4,'L04':6.4,'L05':13.26,'L06':7.29,
      'L07':10.30,'L08':10.87,'L09':5.4,'L10':8.3,'L11':12.3}

def tol(gt):
    return 0.05 if gt < 5 else (0.10 if gt <= 10 else 0.20)

def metrics(bias, gt):
    bias = np.asarray(bias, float); gt = np.asarray(gt, float)
    t = np.array([tol(g) for g in gt])
    return float(np.mean(np.abs(bias))), int((np.abs(bias) <= t).sum()), len(bias)

# --- positions: canonical F6D7492A (verified H->L mapping) ---
reg = json.load(open(REG))
W, H = reg['canonical_size']          # 963 x 951
cx, cy = W/2.0, H/2.0
pos = {}
for h in reg['holes']:
    x, y = h['center']
    pos[h['gt_l_id']] = ((x-cx)/(W/2.0), (y-cy)/(H/2.0), x, y)
assert set(pos) == set(GT), set(pos) ^ set(GT)

def feats(u, v, kind):
    u = np.asarray(u, float); v = np.asarray(v, float)
    if kind == 'poly9':      # Wu Eq.12-13 terms, no intercept
        return np.column_stack([u**3, v**3, u*v**2, u**2*v, u**2, v**2, u*v, u, v])
    if kind == 'poly9int':   # DIAGNOSTIC: Wu terms + intercept (not Wu)
        return np.column_stack([np.ones_like(u), u**3, v**3, u*v**2, u**2*v, u**2, v**2, u*v, u, v])
    if kind == 'quad5':      # linear + quadratic only
        return np.column_stack([u**2, v**2, u*v, u, v])
    if kind == 'quad5int':   # DIAGNOSTIC: quad + intercept
        return np.column_stack([np.ones_like(u), u**2, v**2, u*v, u, v])
    if kind == 'lin2':
        return np.column_stack([u, v])
    raise ValueError(kind)

def feats_scale(gt, kind):
    gt = np.asarray(gt, float)
    if kind == 'scale2':     # DIAGNOSTIC: bias ~ a + b*GT (scale error)
        return np.column_stack([np.ones_like(gt), gt])
    if kind == 'scale1':
        return np.column_stack([gt])
    raise ValueError(kind)

def fit_predict(Xtr, ytr, Xte, kind, ridge=None):
    if ridge is None:
        coef, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
    else:
        A = Xtr.T @ Xtr + ridge*np.eye(Xtr.shape[1])
        coef = np.linalg.solve(A, Xtr.T @ ytr)
    return Xte @ coef, coef

def ols_r2(X, y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = float(((y-pred)**2).sum()); ss_tot = float(((y-y.mean())**2).sum())
    return 1-ss_res/ss_tot if ss_tot > 0 else 0.0, float(np.linalg.cond(X))

df = pd.read_csv(MEAS)
df = df[(df['mode'] == 'EDSR_x4') & (df['method'].isin(['MIC_PY', 'ZERNIKE_LS']))].copy()
df['u'] = df['hole_id'].map(lambda h: pos[h][0])
df['v'] = df['hole_id'].map(lambda h: pos[h][1])
df['tol'] = df['gt_mm'].map(tol)

rows, flip_rows, detail_rows = [], [], []
corr_rows = []
for (cam, method), g in sorted(df.groupby(['camera', 'method'])):
    g = g.sort_values(['photo_id', 'hole_id'])
    photos = sorted(g['photo_id'].unique())
    # --- spatial correlation checks (pooled, and per-hole means n=11) ---
    r_x = stats.pearsonr(g['u'], g['bias_mm']); r_y = stats.pearsonr(g['v'], g['bias_mm'])
    r_gt = stats.pearsonr(g['gt_mm'], g['bias_mm'])
    r_rad = stats.pearsonr(np.sqrt(g['u']**2+g['v']**2), g['bias_mm'])
    mh = g.groupby('hole_id').agg(mbias=('bias_mm','mean'), u=('u','first'), v=('v','first'), gt=('gt_mm','first'))
    r_mx = stats.pearsonr(mh['u'], mh['mbias']); r_my = stats.pearsonr(mh['v'], mh['mbias'])
    r_mgt = stats.pearsonr(mh['gt'], mh['mbias'])
    corr_rows.append(dict(camera=cam, method=method, n=len(g), n_photos=len(photos),
        r_bias_x=round(r_x[0],3), p_bias_x=round(r_x[1],4),
        r_bias_y=round(r_y[0],3), p_bias_y=round(r_y[1],4),
        r_bias_r=round(r_rad[0],3), p_bias_r=round(r_rad[1],4),
        r_bias_gt=round(r_gt[0],3), p_bias_gt=round(r_gt[1],4),
        r_meanbias_x=round(r_mx[0],3), p_meanbias_x=round(r_mx[1],4),
        r_meanbias_y=round(r_my[0],3), p_meanbias_y=round(r_my[1],4),
        r_meanbias_gt=round(r_mgt[0],3), p_meanbias_gt=round(r_mgt[1],4)))
    # --- in-sample fits (all photos) ---
    X9 = feats(g['u'], g['v'], 'poly9'); X5 = feats(g['u'], g['v'], 'quad5')
    y = g['bias_mm'].values
    r2_9, cond9 = ols_r2(X9, y); r2_5, cond5 = ols_r2(X5, y)
    # effective dof: n - p (poly9: 44-9=35; X3: 22-9=13)
    base_mae, base_pass, n = metrics(y, g['gt_mm'].values)
    ins = {}
    for kind, X, ridge in [('poly9', X9, None), ('poly9_ridge1', X9, 1.0),
                           ('poly9_ridge10', X9, 10.0), ('quad5', X5, None),
                           ('poly9int', feats(g['u'], g['v'], 'poly9int'), None),
                           ('quad5int', feats(g['u'], g['v'], 'quad5int'), None),
                           ('scale2', feats_scale(g['gt_mm'], 'scale2'), None),
                           ('lin2', feats(g['u'], g['v'], 'lin2'), None)]:
        pred, _ = fit_predict(X, y, X, kind, ridge)
        ins[kind] = metrics(y - pred, g['gt_mm'].values)
    # mean-only in-sample (subtract overall mean)
    ins['mean_only'] = metrics(y - y.mean(), g['gt_mm'].values)
    # --- leave-one-photo-out ---
    held = {k: [] for k in ['poly9','poly9_ridge1','poly9_ridge10','quad5','lin2','mean_only','oracle',
                            'poly9int','quad5int','scale2']}
    held_base = []
    for ph in photos:
        tr = g[g['photo_id'] != ph]; te = g[g['photo_id'] == ph]
        ytr, yte = tr['bias_mm'].values, te['bias_mm'].values
        for kind, ridge in [('poly9',None),('poly9_ridge1',1.0),('poly9_ridge10',10.0),
                            ('quad5',None),('lin2',None),
                            ('poly9int',None),('quad5int',None)]:
            base_kind = kind.replace('_ridge10', '').replace('_ridge1', '')
            Xtr = feats(tr['u'], tr['v'], base_kind)
            Xte = feats(te['u'], te['v'], base_kind)
            pred, _ = fit_predict(Xtr, ytr, Xte, kind, ridge)
            held[kind].append((yte - pred, te['gt_mm'].values, te['hole_id'].values, te['photo_id'].values))
        Xtr = feats_scale(tr['gt_mm'], 'scale2'); Xte = feats_scale(te['gt_mm'], 'scale2')
        pred, _ = fit_predict(Xtr, ytr, Xte, 'scale2', None)
        held['scale2'].append((yte - pred, te['gt_mm'].values, te['hole_id'].values, te['photo_id'].values))
        held['mean_only'].append((yte - ytr.mean(), te['gt_mm'].values, te['hole_id'].values, te['photo_id'].values))
        # oracle: per-hole mean bias in train
        m = tr.groupby('hole_id')['bias_mm'].mean()
        corr = te['hole_id'].map(m).values
        held['oracle'].append((yte - corr, te['gt_mm'].values, te['hole_id'].values, te['photo_id'].values))
        held_base.append((yte, te['gt_mm'].values))
    def pool(lst):
        b = np.concatenate([x[0] for x in lst]); t = np.concatenate([x[1] for x in lst])
        return metrics(b, t)
    hb = pool(held_base)
    row = dict(camera=cam, mode='EDSR_x4', method=method, n=n, n_photos=len(photos),
               baseline_mae=round(base_mae,4), baseline_pass=base_pass,
               insample_poly9_mae=round(ins['poly9'][0],4), insample_poly9_pass=ins['poly9'][1],
               insample_poly9_r2=round(r2_9,3), cond_poly9=round(cond9,1),
               insample_quad5_mae=round(ins['quad5'][0],4), insample_quad5_pass=ins['quad5'][1],
               insample_quad5_r2=round(r2_5,3),
               insample_meanonly_mae=round(ins['mean_only'][0],4), insample_meanonly_pass=ins['mean_only'][1],
               heldout_poly9_mae=round(pool(held['poly9'])[0],4), heldout_poly9_pass=pool(held['poly9'])[1],
               heldout_ridge1_mae=round(pool(held['poly9_ridge1'])[0],4), heldout_ridge1_pass=pool(held['poly9_ridge1'])[1],
               heldout_ridge10_mae=round(pool(held['poly9_ridge10'])[0],4), heldout_ridge10_pass=pool(held['poly9_ridge10'])[1],
               heldout_quad5_mae=round(pool(held['quad5'])[0],4), heldout_quad5_pass=pool(held['quad5'])[1],
               heldout_lin2_mae=round(pool(held['lin2'])[0],4), heldout_lin2_pass=pool(held['lin2'])[1],
               heldout_poly9int_mae=round(pool(held['poly9int'])[0],4), heldout_poly9int_pass=pool(held['poly9int'])[1],
               heldout_quad5int_mae=round(pool(held['quad5int'])[0],4), heldout_quad5int_pass=pool(held['quad5int'])[1],
               heldout_scale2_mae=round(pool(held['scale2'])[0],4), heldout_scale2_pass=pool(held['scale2'])[1],
               insample_poly9int_mae=round(ins['poly9int'][0],4), insample_poly9int_pass=ins['poly9int'][1],
               insample_scale2_mae=round(ins['scale2'][0],4), insample_scale2_pass=ins['scale2'][1],
               heldout_meanonly_mae=round(pool(held['mean_only'])[0],4), heldout_meanonly_pass=pool(held['mean_only'])[1],
               heldout_oracle_mae=round(pool(held['oracle'])[0],4), heldout_oracle_pass=pool(held['oracle'])[1],
               eff_dof_poly9_train=int((n - n//len(photos)) - 9),
               eff_dof_quad5_train=int((n - n//len(photos)) - 5))
    rows.append(row)
    # --- flips: held-out poly9 corrected vs baseline, per hole-photo ---
    b_all = np.concatenate([x[0] for x in held_base]); t_all = np.concatenate([x[1] for x in held_base])
    c_all = np.concatenate([x[0] for x in held['poly9']])
    holes_all = np.concatenate([x[2] for x in held['poly9']]); ph_all = np.concatenate([x[3] for x in held['poly9']])
    tol_all = np.array([tol(v) for v in t_all])
    bp = np.abs(b_all) <= tol_all; cp = np.abs(c_all) <= tol_all
    for h_, p_, b_, c_, bp_, cp_ in zip(holes_all, ph_all, b_all, c_all, bp, cp):
        detail_rows.append(dict(camera=cam, method=method, photo_id=p_, hole_id=h_,
                                gt_mm=float(GT[h_]), bias_mm=round(float(b_),4),
                                corr_bias_mm=round(float(c_),4),
                                base_pass=bool(bp_), corr_pass=bool(cp_),
                                flip=('fail->pass' if (not bp_ and cp_) else ('pass->fail' if (bp_ and not cp_) else ''))))
    o_all = np.concatenate([x[0] for x in held['oracle']])
    op = np.abs(o_all) <= tol_all
    m_all = np.concatenate([x[0] for x in held['mean_only']])
    mp = np.abs(m_all) <= tol_all
    flip_rows.append(dict(camera=cam, method=method,
        n_heldout=len(b_all),
        poly9_fail_to_pass=int(((~bp)&cp).sum()), poly9_pass_to_fail=int((bp&(~cp)).sum()),
        meanonly_fail_to_pass=int(((~bp)&mp).sum()), meanonly_pass_to_fail=int((bp&(~mp)).sum()),
        oracle_fail_to_pass=int(((~bp)&op).sum()), oracle_pass_to_fail=int((bp&(~op)).sum())))

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/wu_poly_results.csv", index=False)
pd.DataFrame(corr_rows).to_csv(f"{OUT}/wu_poly_correlations.csv", index=False)
pd.DataFrame(flip_rows).to_csv(f"{OUT}/wu_poly_flips.csv", index=False)
pd.DataFrame(detail_rows).to_csv(f"{OUT}/wu_poly_heldout_detail.csv", index=False)
print(res.to_string())
print()
print(pd.DataFrame(corr_rows).to_string())
print()
print(pd.DataFrame(flip_rows).to_string())
