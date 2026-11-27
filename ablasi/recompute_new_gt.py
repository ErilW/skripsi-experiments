"""Recompute Bias/MAE/SD/MaxAE against NEW pin-gauge GT (Eril 27 Nov 2026, handwritten note).
Old GT (caliper): L01 14.12, L02 15.31, L03 3.18, L04 6.15, L05 13.04, L06 7.03,
  L07 10.24, L08 10.31, L09 4.81, L10 8.30, L11 12.32
New GT (pin gauge, handwritten): L01 14.23, L02 15.9, L03 3.40, L04 6.4, L05 13.28,
  L06 7.29, L07 10.30, L08 10.87, L09 5.9, L10 8.3, L11 12.30
Reads scores_rerun_new.csv (4x re-run) and scores_ablasi.csv (ablation scales).
Recomputes error = d_mm - new_gt, aggregates per group, compares old vs new.
Only rows with status OK are scored (same rule as original scoring).
"""
import csv, math, statistics
from collections import defaultdict

NEW_GT = {1:14.23, 2:15.4, 3:3.4, 4:6.4, 5:13.26, 6:7.29, 7:10.30, 8:10.87, 9:5.4, 10:8.3, 11:12.3}
OLD_GT = {1:14.12, 2:15.31, 3:3.18, 4:6.15, 5:13.04, 6:7.03, 7:10.24, 8:10.31, 9:4.81, 10:8.30, 11:12.32}

def metrics(errs):
    n = len(errs)
    if n == 0:
        return None
    bias = sum(errs)/n
    mae = sum(abs(e) for e in errs)/n
    sd = statistics.stdev(errs) if n > 1 else 0.0
    maxae = max(abs(e) for e in errs)
    green = sum(1 for e in errs if abs(e) <= 0.05)
    return dict(n=n, Bias=bias, MAE=mae, SD=sd, MaxAE=maxae, green=green)

def load(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if r.get('status','').strip() != 'OK':
                continue
            try:
                d = float(r['d_mm']); lid = int(r['lid'])
            except (ValueError, KeyError):
                continue
            rows.append((r, d, lid))
    return rows

def aggregate(rows, keyfn):
    groups = defaultdict(list)
    for r, d, lid in rows:
        groups[keyfn(r)].append(d - NEW_GT[lid])
    out = {}
    for k, errs in groups.items():
        out[k] = metrics(errs)
    return out

def aggregate_old(rows, keyfn):
    groups = defaultdict(list)
    for r, d, lid in rows:
        groups[keyfn(r)].append(d - OLD_GT[lid])
    out = {}
    for k, errs in groups.items():
        out[k] = metrics(errs)
    return out

def report(path, keyfn, label):
    rows = load(path)
    print(f"\n===== {label}: {path} ({len(rows)} OK rows) =====")
    new = aggregate(rows, keyfn)
    old = aggregate_old(rows, keyfn)
    print(f"{'group':60s} {'n':>4} | {'Bias_new':>8} {'MAE_new':>8} {'SD_new':>7} {'MaxAE_new':>9} {'grn':>3} || {'Bias_old':>8} {'MAE_old':>8} {'MaxAE_old':>9}")
    for k in sorted(new):
        m, o = new[k], old.get(k)
        ks = str(k)
        print(f"{ks:60s} {m['n']:4d} | {m['Bias']:8.4f} {m['MAE']:8.4f} {m['SD']:7.4f} {m['MaxAE']:9.4f} {m['green']:3d} || {o['Bias']:8.4f} {o['MAE']:8.4f} {o['MaxAE']:9.4f}")
    return new, old

# --- RERUN 4x: final models + RAW + Bicubic, app_MIC variant, per camera (pooled resolusi) ---
def key_rerun(r):
    return (r['model'], r['kamera'], r.get('varian_mic',''))
rerun_new, rerun_old = report(
    '/home/hatch/workspace/hr_test_20261125_rerun/scores_rerun_new.csv',
    key_rerun, 'RERUN 4x (all varian_mic, per model x kamera)')

# Focus: app_MIC only, pooled all cameras, per model
def key_rerun_app(r):
    if r.get('varian_mic','') != 'app_MIC':
        return None
    return (r['model'], 'ALL')
rows = load('/home/hatch/workspace/hr_test_20261125_rerun/scores_rerun_new.csv')
rows_app = [(r,d,l) for (r,d,l) in rows if r.get('varian_mic','')=='app_MIC']
print("\n===== RERUN 4x app_MIC pooled ALL cameras, per model =====")
for name, agg in [('NEW', aggregate(rows_app, lambda r:(r['model'],'ALL'))),
                  ('OLD', aggregate_old(rows_app, lambda r:(r['model'],'ALL')))]:
    for k in sorted(agg):
        m = agg[k]
        print(f"{name} {k[0]:12s} n={m['n']:4d} Bias={m['Bias']:8.4f} MAE={m['MAE']:8.4f} SD={m['SD']:7.4f} MaxAE={m['MaxAE']:9.4f} green={m['green']:3d} ({100*m['green']/m['n']:.1f}%)")

# Per-hole error (app_MIC, pooled models+cameras) old vs new — shows which holes moved
print("\n===== RERUN 4x app_MIC per-hole mean error (pooled all models+cameras) =====")
for lid in range(1,12):
    sub = [(r,d,l) for (r,d,l) in rows_app if l==lid]
    en = [d-NEW_GT[lid] for (r,d,l) in sub]
    eo = [d-OLD_GT[lid] for (r,d,l) in sub]
    print(f"L{lid:02d} oldGT={OLD_GT[lid]:6.2f} newGT={NEW_GT[lid]:6.2f} dGT={NEW_GT[lid]-OLD_GT[lid]:+5.2f} | meanErr NEW={sum(en)/len(en):+7.4f} OLD={sum(eo)/len(eo):+7.4f} | MAE NEW={sum(abs(e) for e in en)/len(en):.4f} OLD={sum(abs(e) for e in eo)/len(eo):.4f} n={len(en)}")

# --- ABLASI: per skala x model, app_MIC, pooled cameras ---
def key_abl(r):
    return (r.get('skala',''), r['model'], r.get('varian_mic',''))
abl_new, abl_old = report(
    '/home/hatch/workspace/hr_test_20261126_ablasi/scores_ablasi.csv',
    key_abl, 'ABLASI (per skala x model x varian_mic, pooled kamera)')

print("\nDONE")
