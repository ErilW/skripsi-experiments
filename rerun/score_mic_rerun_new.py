#!/usr/bin/env python3
"""Skorer MIC 30-varian + app MIC + LS_KONTUR untuk misi re-run SR 25 Nov 2026.

Memakai ulang logika stage4_battery.py (segment_crop, comp_for_crop,
pick_stagnan, kasa, DEFAULTS) dan core/mic.py (measure_hole_mic,
parabola _peak_offset) — TIDAK ada segmentasi baru.

Per citra (crop lubang, grayscale):
- 30 varian grid: offset [-10,-5,0,+5,+10] x dist mask {PRECISE,5,3}
  x parabola {off,on}; diameter_px = 2*dist.max() atau 2*radius_parabola.
- 6 pick: per (mask, parabola), pick_stagnan atas 5 offset (kriteria
  stagnan 0,01 mm, default offset 0) — sama seperti battery.
- 1 app_MIC: mic.py measure_hole_mic(crop) langsung.
- 1 LS_KONTUR: 2*kasa(kontur hole, stride 1).
- Normalisasi: d_px_native = d_px / factor (1 RAW, 4 SR/Bicubic x4);
  d_mm = d_px_native * skala SIMPLE; error = d_mm - GT (GT dari manifest).

Keluaran per citra disimpan sebagai JSON part (resumable) di
logs/parts_rerun_new/<MODEL>__<crop_id>.json, lalu dirakit ke
scores_rerun_new.csv + scores_summary_new.csv.

ADAPTER dari score_mic_rerun.py (skor lama): input SR dari
sr_out_new/<lower>/output/ (webcam + HP menyatu, satu folder per model),
BICUBIC dibuat lokal (PIL BICUBIC x4, sama seperti prep_citra.py),
MODELS_HP ditambah LDL. Logika pengukuran IDENTIK dengan skorer lama.
"""
import os, sys, json, csv, math
import numpy as np
import cv2
from multiprocessing import Pool
from collections import defaultdict

BASE = os.path.expanduser('~/workspace/hr_test_20261125_rerun')
REPO = os.path.expanduser('~/workspace/skripsi_audit/repo/core')
sys.path.insert(0, REPO)
import stage4_battery as B          # noqa: E402
import mic as MICMOD                # noqa: E402

SCALES = {'4K': 0.10103, '2K': 0.15189, '1080': 0.20175, '720': 0.30400,
          'X7': 0.12087, 'X3': 0.05618, 'IP17': 0.06729}
OFFSETS = [-10, -5, 0, 5, 10]
MASKS = [('PRECISE', cv2.DIST_MASK_PRECISE), ('mask5', 5), ('mask3', 3)]
GT_WEB = {1: 14.12, 2: 15.31, 3: 3.18, 4: 6.15, 5: 13.04, 6: 7.03,
          7: 10.24, 8: 10.31, 9: 4.81, 10: 8.30, 11: 12.32}
MODELS_WEB = ['EDSR', 'RCAN', 'SwinIR', 'HAT', 'Real-ESRGAN', 'LDL', 'RAW', 'BICUBIC']
MODELS_HP = ['EDSR', 'RCAN', 'SwinIR', 'HAT', 'Real-ESRGAN', 'LDL', 'RAW', 'BICUBIC']
PARTS = os.path.join(BASE, 'logs', 'parts_rerun_new')
os.makedirs(PARTS, exist_ok=True)
# Input SR baru: satu folder per model (webcam + HP menyatu)
SR_NEW = os.path.join(BASE, 'sr_out_new')
LOWER = {'EDSR': 'edsr', 'RCAN': 'rcan', 'SwinIR': 'swinir', 'HAT': 'hat',
         'Real-ESRGAN': 'realesrgan', 'LDL': 'ldl'}
BICUBIC_NEW = os.path.join(SR_NEW, 'bicubic', 'output')


def _peak_offset(fm, f0, fp):
    """Salinan mekanis _peak_offset di mic.py maximum_inscribed_circle."""
    denom = fm - 2.0 * f0 + fp
    if denom >= 0:
        return 0.0, f0
    offset = 0.5 * (fm - fp) / denom
    offset = float(np.clip(offset, -1.0, 1.0))
    peak = f0 - 0.25 * (fm - fp) * offset
    return offset, float(peak)


def mic_diameter_px(mask, masksize, parabola):
    """Diameter MIC (px, domain crop) dari mask biner uint8."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, masksize)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)
    if max_val <= 0:
        return float('nan')
    if not parabola:
        return 2.0 * float(max_val)
    h, w = dist.shape
    ix, iy = int(max_loc[0]), int(max_loc[1])
    radius = float(max_val)
    peak_x = peak_y = radius
    if 0 < ix < w - 1:
        _, peak_x = _peak_offset(float(dist[iy, ix - 1]), radius,
                                 float(dist[iy, ix + 1]))
    if 0 < iy < h - 1:
        _, peak_y = _peak_offset(float(dist[iy - 1, ix]), radius,
                                 float(dist[iy + 1, ix]))
    return 2.0 * (0.5 * (peak_x + peak_y))


def score_crop(gray, factor, scale):
    """Skor satu crop. Return dict varian -> diameter_px (domain crop).

    Raises ValueError bila segmentasi rute grid gagal (tidak ada komponen).
    """
    holes0 = B.segment_crop(gray, 0)
    if not holes0:
        raise ValueError('segment_crop(offset=0): tidak ada komponen lolos filter')
    hole0 = max(holes0, key=lambda h: h['area'])
    out = {}
    # LS_KONTUR (stride 1), seperti battery
    out['LS_KONTUR'] = 2.0 * float(B.kasa(hole0['contour'][::1])[2])
    # Grid 30 varian: per offset, satu mask per dist-mask
    sweep = {}  # (masklabel, parabola) -> {offset: d_px}
    for mlab, msize in MASKS:
        for para in (False, True):
            sweep[(mlab, para)] = {}
    for off in OFFSETS:
        comp = B.comp_for_crop(gray, hole0, off)
        if comp is None:
            for key in sweep:
                sweep[key][off] = float('nan')
            continue
        x, y, w, h = comp['bbox']
        mask = (comp['lab'][y:y + h, x:x + w] == comp['label']).astype(np.uint8)
        for mlab, msize in MASKS:
            for para in (False, True):
                sweep[(mlab, para)][off] = mic_diameter_px(mask, msize, para)
    for (mlab, para), sw in sweep.items():
        pname = 'para' if para else 'nopara'
        for off, d in sw.items():
            out[f'grid_{mlab}_{pname}_off{off}'] = float(d)
        # pick_stagnan atas 5 offset; mmpp = skala/factor (domain crop),
        # persis run_stage4_fullgrid.py (mmpp = SCALES[res]/factor)
        pick, _status = B.pick_stagnan(sw, scale / factor, 0)
        out[f'pick_{mlab}_{pname}'] = float(sw[pick])
    # App MIC (mic.py: Otsu + blur + morph close + komponen terdekat pusat,
    # PRECISE + parabola)
    app = MICMOD.measure_hole_mic(gray)
    if 'error' in app:
        out['app_MIC'] = float('nan')
        out['_app_error'] = app['error']
    else:
        out['app_MIC'] = float(app['diameter_px'])
    return out


def part_path(model, crop_id):
    return os.path.join(PARTS, f'{model}__{crop_id}.json')


def _citra_path(model, crop_id, raw_base):
    """Path citra satu entri (I/O saja): RAW dari crops asli, BICUBIC lokal,
    SR dari sr_out_new/<lower>/output/."""
    if model == 'RAW':
        return (os.path.join(raw_base, 'crops', crop_id + '.png'),
                'crop asli tidak ada di crops/')
    if model == 'BICUBIC':
        return (os.path.join(BICUBIC_NEW, crop_id + '.png'),
                'file Bicubic tidak ada di sr_out_new/bicubic/output/')
    return (os.path.join(SR_NEW, LOWER[model], 'output', crop_id + '.png'),
            'file SR tidak ada di sr_out_new/%s/output/' % LOWER[model])


def build_entries(scope):
    """Daftar entri {crop_id,kamera,resolusi,foto,lid,gt,model,factor,scale,path}."""
    entries = []
    if scope in ('all', 'webcam'):
        base = os.path.expanduser('~/workspace/hr_test_20261119/mission_fullgrid')
        man = json.load(open(os.path.join(base, 'manifest_crops.json')))['crops']
        for c in man:
            for model in MODELS_WEB:
                factor = 1 if model == 'RAW' else 4
                p, reason = _citra_path(model, c['crop_id'], base)
                ok = os.path.exists(p)
                entries.append({'crop_id': c['crop_id'], 'kamera': 'WEBCAM',
                                'resolusi': c['res'], 'foto': c['photo'],
                                'lid': c['lid'], 'gt': c['gt'], 'model': model,
                                'factor': factor, 'scale': SCALES[c['res']],
                                'path': p if ok else None,
                                'missing_reason': None if ok else reason})
    if scope in ('all', 'hp'):
        base = os.path.expanduser('~/workspace/hr_test_20261121_hp')
        mans = []
        for fn in ('manifest_crops_hp.json', 'manifest_crops_ip17.json'):
            mans.extend(json.load(open(os.path.join(base, fn)))['crops'])
        for c in mans:
            phone = c['phone']
            for model in MODELS_HP:
                factor = 1 if model == 'RAW' else 4
                p, reason = _citra_path(model, c['crop_id'], base)
                ok = os.path.exists(p)
                entries.append({'crop_id': c['crop_id'], 'kamera': phone,
                                'resolusi': 'native', 'foto': c['photo'],
                                'lid': c['lid'], 'gt': c['gt'], 'model': model,
                                'factor': factor, 'scale': SCALES[phone],
                                'path': p if ok else None,
                                'missing_reason': None if ok else reason})
    return entries


def make_bicubic():
    """Buat Bicubic x4 (PIL Image.BICUBIC, sama seperti prep_citra.py) untuk
    semua 286 crop (webcam + HP) ke sr_out_new/bicubic/output/."""
    from PIL import Image
    os.makedirs(BICUBIC_NEW, exist_ok=True)
    crops = []
    base_web = os.path.expanduser('~/workspace/hr_test_20261119/mission_fullgrid')
    for c in json.load(open(os.path.join(base_web, 'manifest_crops.json')))['crops']:
        crops.append((c['crop_id'], os.path.join(base_web, 'crops', c['crop_id'] + '.png')))
    base_hp = os.path.expanduser('~/workspace/hr_test_20261121_hp')
    for fn in ('manifest_crops_hp.json', 'manifest_crops_ip17.json'):
        for c in json.load(open(os.path.join(base_hp, fn)))['crops']:
            crops.append((c['crop_id'], os.path.join(base_hp, 'crops', c['crop_id'] + '.png')))
    n_new = 0
    for cid, src in crops:
        dst = os.path.join(BICUBIC_NEW, cid + '.png')
        if os.path.exists(dst):
            continue
        img = Image.open(src)
        w, h = img.size
        img.resize((4 * w, 4 * h), Image.BICUBIC).save(dst)
        n_new += 1
    print(f'BICUBIC: {len(crops)} crop, {n_new} dibuat baru di {BICUBIC_NEW}', flush=True)


def work(entry):
    model, cid = entry['model'], entry['crop_id']
    outp = part_path(model, cid)
    if os.path.exists(outp):
        return (model, cid, 'SKIP')
    rec = {k: entry[k] for k in ('crop_id', 'kamera', 'resolusi', 'foto', 'lid',
                                 'gt', 'model', 'factor', 'scale')}
    if entry['path'] is None:
        rec['status'] = 'MISSING'
        rec['note'] = entry['missing_reason']
        json.dump(rec, open(outp, 'w'))
        return (model, cid, 'MISSING')
    try:
        gray = cv2.imread(entry['path'], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise IOError('imread None: %s' % entry['path'])
        d = score_crop(gray, entry['factor'], entry['scale'])
        rec['status'] = 'OK'
        rec['diameters_px'] = {k: (None if (v is None or (isinstance(v, float) and math.isnan(v))) else round(float(v), 4))
                               for k, v in d.items() if not k.startswith('_')}
        if '_app_error' in d:
            rec['app_error'] = d['_app_error']
        json.dump(rec, open(outp, 'w'))
        return (model, cid, 'OK')
    except Exception as e:
        rec['status'] = 'ERROR'
        rec['note'] = f'{type(e).__name__}: {e}'
        json.dump(rec, open(outp, 'w'))
        return (model, cid, 'ERROR')


def run(scope):
    entries = build_entries(scope)
    todo = [e for e in entries if not os.path.exists(part_path(e['model'], e['crop_id']))]
    print(f'total entri {len(entries)}, belum diskor {len(todo)}', flush=True)
    done = err = miss = 0
    if todo:
        with Pool(2) as pool:
            for i, (m, c, st) in enumerate(pool.imap_unordered(work, todo, chunksize=2), 1):
                if st == 'OK':
                    done += 1
                elif st == 'ERROR':
                    err += 1
                    print(f'[{i}/{len(todo)}] ERROR {m} {c}', flush=True)
                else:
                    miss += 1
                if i % 200 == 0:
                    print(f'[{i}/{len(todo)}] ok {done} error {err} missing {miss}', flush=True)
    print(f'SELESAI skor {scope}: ok {done}, error {err}, missing {miss}', flush=True)


def load_parts():
    recs = []
    for fn in sorted(os.listdir(PARTS)):
        if fn.endswith('.json'):
            recs.append(json.load(open(os.path.join(PARTS, fn))))
    return recs


def assemble():
    """Rakit scores_rerun_new.csv + scores_summary_new.csv dari parts."""
    recs = load_parts()
    rows = []
    for r in recs:
        base = {k: r[k] for k in ('crop_id', 'kamera', 'resolusi', 'foto', 'lid', 'gt', 'model')}
        if r['status'] != 'OK':
            rows.append({**base, 'varian_mic': 'ALL', 'metode': 'MIC',
                         'd_mm': '', 'error': '', 'status': r['status'],
                         'note': r.get('note', '')})
            continue
        for varian, dpx in r['diameters_px'].items():
            metode = 'LS_KONTUR' if varian == 'LS_KONTUR' else 'MIC'
            if dpx is None:
                rows.append({**base, 'varian_mic': varian, 'metode': metode,
                             'd_mm': '', 'error': '', 'status': 'ERROR',
                             'note': 'nilai NaN (komponen offset tidak ditemukan)'
                             if varian.startswith(('grid_', 'pick_')) else
                             r.get('app_error', 'app MIC gagal')})
                continue
            dmm = round(dpx / r['factor'] * r['scale'], 4)
            rows.append({**base, 'varian_mic': varian, 'metode': metode,
                         'd_mm': dmm, 'error': round(dmm - r['gt'], 4),
                         'status': 'OK', 'note': ''})
    rows.sort(key=lambda x: (x['kamera'], x['resolusi'], x['foto'], x['lid'],
                             x['model'], x['varian_mic']))
    fields = ['crop_id', 'kamera', 'resolusi', 'foto', 'lid', 'gt', 'model',
              'varian_mic', 'metode', 'd_mm', 'error', 'status', 'note']
    with open(os.path.join(BASE, 'scores_rerun_new.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f'scores_rerun_new.csv: {len(rows)} baris', flush=True)
    # Summary per model x kamera x resolusi x varian x metode
    groups = defaultdict(list)
    per_hole = defaultdict(lambda: defaultdict(list))
    for x in rows:
        if x['status'] != 'OK' or x['error'] == '':
            continue
        key = (x['model'], x['kamera'], x['resolusi'], x['varian_mic'], x['metode'])
        groups[key].append(float(x['error']))
        per_hole[key][x['lid']].append(float(x['error']))
    srows = []
    for key in sorted(groups):
        e = np.array(groups[key])
        hole_means = [np.mean(v) for v in per_hole[key].values()]
        srows.append({'model': key[0], 'kamera': key[1], 'resolusi': key[2],
                      'varian_mic': key[3], 'metode': key[4], 'n': len(e),
                      'Bias': round(float(e.mean()), 4),
                      'MAE': round(float(np.abs(e).mean()), 4),
                      'SD': round(float(e.std(ddof=1)), 4) if len(e) > 1 else '',
                      'MaxAE': round(float(np.abs(e).max()), 4),
                      'hijau_per_pengukuran': int((np.abs(e) <= 0.05).sum()),
                      'hijau_per_lubang': int(sum(1 for m in hole_means if abs(m) <= 0.05)),
                      'n_lubang': len(hole_means)})
    with open(os.path.join(BASE, 'scores_summary_new.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['model', 'kamera', 'resolusi', 'varian_mic',
                                          'metode', 'n', 'Bias', 'MAE', 'SD', 'MaxAE',
                                          'hijau_per_pengukuran', 'hijau_per_lubang', 'n_lubang'])
        w.writeheader()
        w.writerows(srows)
    print(f'scores_summary_new.csv: {len(srows)} kombinasi', flush=True)
    return rows, srows


if __name__ == '__main__':
    scope = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if scope == 'assemble':
        assemble()
    elif scope == 'bicubic':
        make_bicubic()
    else:
        run(scope)
        assemble()
