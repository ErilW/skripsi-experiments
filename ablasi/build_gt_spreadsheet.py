"""Build Google Sheets workbook with ALL GT-baru recomputation results.
Sheets: GT Baru | Rerun 4x per kamera | Ablasi per skala | Per lubang | Threshold
Uses hatch_gws_cli. Run once.
"""
import csv, statistics, subprocess, json
from collections import defaultdict

NEW_GT = {1:14.23, 2:15.4, 3:3.4, 4:6.4, 5:13.26, 6:7.29, 7:10.30, 8:10.87, 9:5.4, 10:8.3, 11:12.3}
OLD_GT = {1:14.12, 2:15.31, 3:3.18, 4:6.15, 5:13.04, 6:7.03, 7:10.24, 8:10.31, 9:4.81, 10:8.30, 11:12.32}

def agg(errs):
    n = len(errs)
    if n == 0: return None
    return (sum(errs)/n, sum(abs(e) for e in errs)/n,
            statistics.stdev(errs) if n > 1 else 0.0, max(abs(e) for e in errs),
            sum(1 for e in errs if abs(e) <= 0.05),
            sum(1 for e in errs if abs(e) <= 0.1), n)

def cli(*args):
    out = subprocess.run(['/opt/hatch/bin/hatch_gws_cli'] + list(args),
                         capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(out.stdout + out.stderr)
    return json.loads(out.stdout)

# ---- load data ----
rerun = []
with open('/home/hatch/workspace/hr_test_20261125_rerun/scores_rerun_new.csv') as f:
    for r in csv.DictReader(f):
        if r['status'] == 'OK' and r['varian_mic'] == 'app_MIC':
            rerun.append(r)
abl = []
with open('/home/hatch/workspace/hr_test_20261126_ablasi/scores_ablasi.csv') as f:
    for r in csv.DictReader(f):
        if r['status'] == 'OK' and r.get('varian_mic') == 'app_MIC':
            abl.append(r)

MODELS = ['RAW', 'BICUBIC', 'EDSR', 'HAT', 'Real-ESRGAN']
KAMS = ['IP17', 'WEBCAM', 'X3', 'X7']

# ---- Sheet 1: GT Baru ----
s1 = [['Lubang', 'GT lama (jangka sorong) mm', 'GT baru (pin gauge) mm', 'Selisih mm']]
for lid in range(1, 12):
    s1.append([f'L{lid:02d}', OLD_GT[lid], NEW_GT[lid], round(NEW_GT[lid]-OLD_GT[lid], 2)])

# ---- Sheet 2: Rerun 4x per kamera (old vs new GT) ----
s2 = [['Kamera', 'Model', 'GT', 'Bias mm', 'MAE mm', 'SD mm', 'MaxAE mm',
       'Hijau (|e|<=0.05)', 'n', 'Hijau %', '<=0.1 mm', '<=0.1 %']]
for kam in KAMS:
    for mod in MODELS:
        for tag, GT in [('Lama', OLD_GT), ('Baru', NEW_GT)]:
            errs = [float(r['d_mm']) - GT[int(r['lid'])] for r in rerun
                    if r['model'] == mod and r['kamera'] == kam]
            a = agg(errs)
            if not a: continue
            b, mae, sd, mx, gr, tol, n = a
            s2.append([kam, mod, tag, round(b, 4), round(mae, 4), round(sd, 4),
                       round(mx, 4), gr, n, round(100*gr/n, 1), tol, round(100*tol/n, 1)])

# ---- Sheet 3: Ablasi per skala (new GT, app_MIC, pooled kamera) ----
s3 = [['Skala', 'Model', 'Bias mm', 'MAE mm', 'SD mm', 'MaxAE mm',
       'Hijau (|e|<=0.05)', 'n', 'Hijau %', '<=0.1 mm', '<=0.1 %']]
for sk in ['2', '3', '8', '16']:
    for mod in ['BICUBIC', 'EDSR', 'HAT', 'Real-ESRGAN']:
        errs = [float(r['d_mm']) - NEW_GT[int(r['lid'])] for r in abl
                if r.get('skala') == sk and r['model'] == mod]
        a = agg(errs)
        if not a: continue
        b, mae, sd, mx, gr, tol, n = a
        s3.append([sk + 'x', mod, round(b, 4), round(mae, 4), round(sd, 4),
                   round(mx, 4), gr, n, round(100*gr/n, 1), tol, round(100*tol/n, 1)])
# RAW baseline (rerun 4x) as reference row
errs = [float(r['d_mm']) - NEW_GT[int(r['lid'])] for r in rerun if r['model'] == 'RAW']
b, mae, sd, mx, gr, tol, n = agg(errs)
s3.append(['RAW (ref 4x)', 'RAW', round(b, 4), round(mae, 4), round(sd, 4),
           round(mx, 4), gr, n, round(100*gr/n, 1), tol, round(100*tol/n, 1)])

# ---- Sheet 4: Per lubang (mean error old vs new GT, pooled models) ----
s4 = [['Lubang', 'GT lama', 'GT baru', 'MeanErr GT lama mm', 'MeanErr GT baru mm',
       'MAE GT lama mm', 'MAE GT baru mm', 'n']]
for lid in range(1, 12):
    row = [f'L{lid:02d}', OLD_GT[lid], NEW_GT[lid]]
    for GT in (OLD_GT, NEW_GT):
        errs = [float(r['d_mm']) - GT[lid] for r in rerun if int(r['lid']) == lid]
        row.append(round(sum(errs)/len(errs), 4))
        row.append(round(sum(abs(e) for e in errs)/len(errs), 4))
    row.append(len([r for r in rerun if int(r['lid']) == lid]))
    # reorder: mean lama, mean baru, mae lama, mae baru
    s4.append([row[0], row[1], row[2], row[3], row[5], row[4], row[6], row[7]])
# fix header order to match: MeanErr lama, MeanErr baru, MAE lama, MAE baru
s4[0] = ['Lubang', 'GT lama', 'GT baru', 'MeanErr GT lama mm', 'MeanErr GT baru mm',
         'MAE GT lama mm', 'MAE GT baru mm', 'n']

# ---- Sheet 5: Threshold (lubang dgn |meanErr|<=threshold, per model) ----
s5 = [['Model', 'GT', 'Lubang |meanErr|<=0.05 mm', 'Lubang |meanErr|<=0.1 mm',
       'Lubang gagal (>0.1 mm)']]
for mod in MODELS:
    for tag, GT in [('Lama', OLD_GT), ('Baru', NEW_GT)]:
        g05 = g10 = 0; gagal = []
        for lid in range(1, 12):
            errs = [float(r['d_mm']) - GT[lid] for r in rerun
                    if r['model'] == mod and int(r['lid']) == lid]
            if not errs: continue
            me = abs(sum(errs)/len(errs))
            if me <= 0.05: g05 += 1
            if me <= 0.1: g10 += 1
            else: gagal.append(f'L{lid:02d}')
        s5.append([mod, tag, f'{g05}/11', f'{g10}/11', ', '.join(gagal) if gagal else '-'])

# ---- Create spreadsheet ----
sp = cli('sheets', 'spreadsheets', 'create',
         '--json', json.dumps({'properties': {'title': 'Hasil GT Baru - SR vs RAW (27 Nov 2026)'}}))
sid = sp['spreadsheetId']
print('spreadsheetId:', sid)
print('url:', sp.get('spreadsheetUrl'))

tabs = [('GT Baru', s1), ('Rerun 4x per kamera', s2), ('Ablasi per skala', s3),
        ('Per lubang', s4), ('Threshold', s5)]
for i, (title, values) in enumerate(tabs):
    if i == 0:
        # rename default Sheet1
        cli('sheets', 'spreadsheets', 'batchUpdate',
            '--params', json.dumps({'spreadsheetId': sid}),
            '--json', json.dumps({'requests': [
                {'updateSheetProperties': {'properties': {'sheetId': 0, 'title': title},
                                           'fields': 'title'}}]}))
    else:
        cli('sheets', 'spreadsheets', 'batchUpdate',
            '--params', json.dumps({'spreadsheetId': sid}),
            '--json', json.dumps({'requests': [
                {'addSheet': {'properties': {'title': title}}}]}))
    cli('sheets', 'spreadsheets', 'values', 'update',
        '--params', json.dumps({'spreadsheetId': sid, 'range': f'{title}!A1',
                                'valueInputOption': 'USER_ENTERED'}),
        '--json', json.dumps({'values': values}))
    print('wrote', title, len(values)-1, 'rows')
print('DONE')
