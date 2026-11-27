#!/usr/bin/env python3
"""Skorer MIC ablasi skala+ukuran model (Worker-4, misi ablasi 26 Nov 2026).

ADAPTER dari score_mic_rerun_new.py (misi re-run 25-26 Nov 2026):
- Badan fungsi ukur IDENTIK, tidak diubah satu baris pun:
  _peak_offset, mic_diameter_px, score_crop (30 varian grid + 6 pick +
  app_MIC + LS_KONTUR, memakai stage4_battery.py dan core/mic.py).
- Yang BERUBAH hanya konfigurasi I/O:
  * factor (skala SR) jadi parameter per sel (--skala 2/3/8/16),
    bukan lagi hardcoded 1 RAW / 4 SR; --skala 4 dipertahankan HANYA
    untuk validasi reproduksi angka re-run;
  * direktori input jadi parameter (--input-dir), bukan lagi
    sr_out_new/<model>/output/;
  * cakupan kamera jadi parameter (--scope webcam/hp/all, default all):
    286 crop (webcam 176 + HP 110: X7 44, X3 22, IP17 44);
  * satu sel = satu model x satu tier x satu skala, dicatat di kolom
    model/tier/skala pada CSV;
  * parts + CSV ditulis di folder misi ablasi, bukan folder re-run.

Pemakaian (lihat SCORING_README.md):
  score_mic_ablasi.py score --model EDSR --tier L --skala 4 --input-dir <dir>
  score_mic_ablasi.py assemble

Rumus penggaris (sama seperti re-run): d_mm = d_px / factor * skala,
skala webcam SIMPLE (4K 0,10103; 2K 0,15189; 1080 0,20175; 720 0,30400).
GT jangka sorong 11 lubang hanya penilai.
"""
import argparse
import os, sys, json, csv, math
import numpy as np
import cv2
from multiprocessing import Pool
from collections import defaultdict

ABL = os.path.expanduser('~/workspace/hr_test_20261126_ablasi')
REPO = os.path.expanduser('~/workspace/skripsi_audit/repo/core')
sys.path.insert(0, REPO)
import stage4_battery as B          # noqa: E402
import mic as MICMOD                # noqa: E402

SCALES = {'4K': 0.10103, '2K': 0.15189, '1080': 0.20175, '720': 0.30400,
          'X7': 0.12087, 'X3': 0.05618, 'IP17': 0.06729}
# Skala SIMPLE webcam (4K/2K/1080/720) + HP (X7/X3/IP17), sama seperti re-run.
OFFSETS = [-10, -5, 0, 5, 10]
MASKS = [('PRECISE', cv2.DIST_MASK_PRECISE), ('mask5', 5), ('mask3', 3)]
GT_WEB = {1: 14.12, 2: 15.31, 3: 3.18, 4: 6.15, 5: 13.04, 6: 7.03,
          7: 10.24, 8: 10.31, 9: 4.81, 10: 8.30, 11: 12.32}
# Default I/O misi ablasi (bisa di-override lewat CLI)
PARTS_DEFAULT = os.path.join(ABL, 'logs', 'parts_ablasi')
OUT_DEFAULT = ABL
# PARTS/OUT di-set dari CLI di main(); default di bawah dipakai bila
# modul diimpor tanpa main.
PARTS = PARTS_DEFAULT
OUT = OUT_DEFAULT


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


def part_path(model, tier, skala, crop_id):
    return os.path.join(PARTS, f'{model}__{tier}__x{skala}__{crop_id}.json')


def build_entries(model, tier, factor, input_dir, scope='all'):
    """Daftar entri satu sel ablasi: 1 model/tier/skala x 286 crop.

    scope 'webcam' = 176 crop webcam; 'hp' = 110 crop HP (X7/X3/IP17);
    'all' = 286 crop. factor = skala SR sel ini (2/3/8/16; 1 untuk RAW).
    Input: direktori berisi <crop_id>.png (nama file sama dengan crop).
    """
    entries = []

    def add(c, kamera, resolusi, scale):
        p = os.path.join(input_dir, c['crop_id'] + '.png')
        ok = os.path.exists(p)
        entries.append({'crop_id': c['crop_id'], 'kamera': kamera,
                        'resolusi': resolusi, 'foto': c['photo'],
                        'lid': c['lid'], 'gt': c['gt'], 'model': model,
                        'tier': tier, 'skala': factor,
                        'factor': factor, 'scale': scale,
                        'path': p if ok else None,
                        'missing_reason': None if ok else
                        f'file tidak ada di {input_dir}/'})

    if scope in ('all', 'webcam'):
        base = os.path.expanduser('~/workspace/hr_test_20261119/mission_fullgrid')
        man = json.load(open(os.path.join(base, 'manifest_crops.json')))['crops']
        for c in man:
            add(c, 'WEBCAM', c['res'], SCALES[c['res']])
    if scope in ('all', 'hp'):
        base = os.path.expanduser('~/workspace/hr_test_20261121_hp')
        mans = []
        for fn in ('manifest_crops_hp.json', 'manifest_crops_ip17.json'):
            mans.extend(json.load(open(os.path.join(base, fn)))['crops'])
        for c in mans:
            add(c, c['phone'], 'native', SCALES[c['phone']])
    return entries


def work(entry):
    model, tier, skala, cid = entry['model'], entry['tier'], entry['skala'], entry['crop_id']
    outp = part_path(model, tier, skala, cid)
    if os.path.exists(outp):
        return (model, tier, skala, cid, 'SKIP')
    rec = {k: entry[k] for k in ('crop_id', 'kamera', 'resolusi', 'foto', 'lid',
                                 'gt', 'model', 'tier', 'skala', 'factor', 'scale')}
    if entry['path'] is None:
        rec['status'] = 'MISSING'
        rec['note'] = entry['missing_reason']
        json.dump(rec, open(outp, 'w'))
        return (model, tier, skala, cid, 'MISSING')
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
        return (model, tier, skala, cid, 'OK')
    except Exception as e:
        rec['status'] = 'ERROR'
        rec['note'] = f'{type(e).__name__}: {e}'
        json.dump(rec, open(outp, 'w'))
        return (model, tier, skala, cid, 'ERROR')


def run(model, tier, factor, input_dir, scope='all', workers=2):
    entries = build_entries(model, tier, factor, input_dir, scope)
    todo = [e for e in entries
            if not os.path.exists(part_path(e['model'], e['tier'], e['skala'], e['crop_id']))]
    print(f'sel {model} tier={tier} x{factor} scope={scope} dari {input_dir}: '
          f'total entri {len(entries)}, belum diskor {len(todo)}', flush=True)
    done = err = miss = 0
    if todo:
        with Pool(workers) as pool:
            for i, (m, t, s, c, st) in enumerate(pool.imap_unordered(work, todo, chunksize=2), 1):
                if st == 'OK':
                    done += 1
                elif st == 'ERROR':
                    err += 1
                    print(f'[{i}/{len(todo)}] ERROR {m} {t} x{s} {c}', flush=True)
                else:
                    miss += 1
                if i % 200 == 0:
                    print(f'[{i}/{len(todo)}] ok {done} error {err} missing {miss}', flush=True)
    print(f'SELESAI skor {model} {tier} x{factor}: ok {done}, error {err}, missing {miss}', flush=True)


def load_parts():
    recs = []
    for fn in sorted(os.listdir(PARTS)):
        if fn.endswith('.json'):
            recs.append(json.load(open(os.path.join(PARTS, fn))))
    return recs


def assemble():
    """Rakit scores_ablasi.csv + scores_summary_ablasi.csv dari parts.

    Baris detail: satu baris per (crop, sel model/tier/skala, varian MIC).
    Summary: satu baris per (model, tier, skala, kamera, resolusi,
    varian_mic, metode) dengan Bias/MAE/SD/MaxAE/hijau — rumus metrik sama
    seperti re-run (pooled = gabungan semua pengukuran mentah).
    """
    recs = load_parts()
    rows = []
    for r in recs:
        base = {k: r[k] for k in ('crop_id', 'kamera', 'resolusi', 'foto', 'lid', 'gt',
                                  'model', 'tier', 'skala')}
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
                             x['model'], x['tier'], x['skala'], x['varian_mic']))
    fields = ['crop_id', 'kamera', 'resolusi', 'foto', 'lid', 'gt', 'model',
              'tier', 'skala', 'varian_mic', 'metode', 'd_mm', 'error', 'status', 'note']
    with open(os.path.join(OUT, 'scores_ablasi.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f'scores_ablasi.csv: {len(rows)} baris', flush=True)
    # Summary per model x tier x skala x kamera x resolusi x varian x metode
    groups = defaultdict(list)
    per_hole = defaultdict(lambda: defaultdict(list))
    for x in rows:
        if x['status'] != 'OK' or x['error'] == '':
            continue
        key = (x['model'], x['tier'], x['skala'], x['kamera'], x['resolusi'],
               x['varian_mic'], x['metode'])
        groups[key].append(float(x['error']))
        per_hole[key][x['lid']].append(float(x['error']))
    srows = []
    for key in sorted(groups):
        e = np.array(groups[key])
        hole_means = [np.mean(v) for v in per_hole[key].values()]
        srows.append({'model': key[0], 'tier': key[1], 'skala': key[2],
                      'kamera': key[3], 'resolusi': key[4],
                      'varian_mic': key[5], 'metode': key[6], 'n': len(e),
                      'Bias': round(float(e.mean()), 4),
                      'MAE': round(float(np.abs(e).mean()), 4),
                      'SD': round(float(e.std(ddof=1)), 4) if len(e) > 1 else '',
                      'MaxAE': round(float(np.abs(e).max()), 4),
                      'hijau_per_pengukuran': int((np.abs(e) <= 0.05).sum()),
                      'hijau_per_lubang': int(sum(1 for m in hole_means if abs(m) <= 0.05)),
                      'n_lubang': len(hole_means)})
    with open(os.path.join(OUT, 'scores_summary_ablasi.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['model', 'tier', 'skala', 'kamera',
                                          'resolusi', 'varian_mic', 'metode',
                                          'n', 'Bias', 'MAE', 'SD', 'MaxAE',
                                          'hijau_per_pengukuran', 'hijau_per_lubang', 'n_lubang'])
        w.writeheader()
        w.writerows(srows)
    print(f'scores_summary_ablasi.csv: {len(srows)} kombinasi', flush=True)
    return rows, srows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Skorer MIC ablasi skala+ukuran model')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p_score = sub.add_parser('score', help='skor satu sel (model x tier x skala)')
    p_score.add_argument('--model', required=True,
                         help='nama model, mis. EDSR, HAT, Real-ESRGAN, BICUBIC, RAW')
    p_score.add_argument('--tier', default='',
                         help='tier ukuran model, mis. S/M/L, baseline/full, compact/full; '
                              'kosongkan untuk BICUBIC/RAW')
    p_score.add_argument('--skala', type=int, required=True, choices=[1, 2, 3, 4, 8, 16],
                         help='factor skala SR sel ini (1=RAW, 4=hanya validasi '
                              're-run, 8=cascade 2x+4x, 16=cascade 4x+4x)')
    p_score.add_argument('--input-dir', required=True,
                         help='direktori berisi <crop_id>.png output sel ini')
    p_score.add_argument('--scope', default='all', choices=['webcam', 'hp', 'all'],
                         help='kamera yang diskor (default all = 286 crop)')
    p_score.add_argument('--parts-dir', default=PARTS_DEFAULT)
    p_score.add_argument('--workers', type=int, default=2)
    p_asm = sub.add_parser('assemble', help='rakit CSV dari semua parts')
    p_asm.add_argument('--parts-dir', default=PARTS_DEFAULT)
    p_asm.add_argument('--out-dir', default=OUT_DEFAULT)
    args = ap.parse_args()
    if args.cmd == 'score':
        PARTS = args.parts_dir
        os.makedirs(PARTS, exist_ok=True)
        run(args.model, args.tier, args.skala, args.input_dir,
            scope=args.scope, workers=args.workers)
    else:
        PARTS = args.parts_dir
        OUT = args.out_dir
        os.makedirs(OUT, exist_ok=True)
        assemble()
