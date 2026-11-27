#!/usr/bin/env python3
"""Bicubic baseline ablasi skala — GRID BARU Eril 26 Nov 23:48 WIB.

Skala: 2x, 3x, 8x, 16x. 4x TIDAK diulang (baseline 4x sudah ada dari re-run).
  8x  = bicubic 2x lalu bicubic 4x pada hasilnya (cascade).
  16x = bicubic 4x lalu bicubic 4x pada hasilnya (cascade).
Kamera: SEMUA kamera, 286 crop (webcam 176 + HP 110: X7 44, X3 22, IP17 44).

Wajib pakai cara yang SAMA seperti make_bicubic di score_mic_rerun_new.py:
PIL Image.resize((k*w, k*h), Image.BICUBIC) — jangan pakai metode resize lain.

Output: ~/workspace/hr_test_20261126_ablasi/sr_out/bicubic_x{2,3,8,16}/
(nama file sama dengan crop). Folder lama bicubic_x4/ (webcam saja, 176)
dan bicubic_casc/ (webcam saja, 176) dipertahankan sebagai arsip grid lama,
BUKAN bagian grid baru.
"""
import json
import os

from PIL import Image

WEB = os.path.expanduser('~/workspace/hr_test_20261119/mission_fullgrid')
HP = os.path.expanduser('~/workspace/hr_test_20261121_hp')
OUT = os.path.expanduser('~/workspace/hr_test_20261126_ablasi/sr_out')


def bicubic(img, k):
    """Satu langkah bicubic, persis make_bicubic di score_mic_rerun_new.py."""
    w, h = img.size
    return img.resize((k * w, k * h), Image.BICUBIC)


def load_crops():
    """Semua 286 crop: (crop_id, path)."""
    crops = []
    for c in json.load(open(os.path.join(WEB, 'manifest_crops.json')))['crops']:
        crops.append((c['crop_id'], os.path.join(WEB, 'crops', c['crop_id'] + '.png')))
    for fn in ('manifest_crops_hp.json', 'manifest_crops_ip17.json'):
        for c in json.load(open(os.path.join(HP, fn)))['crops']:
            crops.append((c['crop_id'], os.path.join(HP, 'crops', c['crop_id'] + '.png')))
    return crops


def main():
    crops = load_crops()
    print(f'{len(crops)} crop (webcam + HP) dari manifest', flush=True)
    # Skala langsung: (tag folder, [langkah cascade])
    plan = [('bicubic_x2', [2]),
            ('bicubic_x3', [3]),
            ('bicubic_x8', [2, 4]),
            ('bicubic_x16', [4, 4])]
    for tag, steps in plan:
        outdir = os.path.join(OUT, tag)
        os.makedirs(outdir, exist_ok=True)
        n_new = 0
        for cid, src in crops:
            dst = os.path.join(outdir, cid + '.png')
            if os.path.exists(dst):
                continue
            img = Image.open(src)
            for k in steps:
                img = bicubic(img, k)
            img.save(dst)
            n_new += 1
        total = len(os.listdir(outdir))
        print(f'{tag} (langkah {steps}): {total} file di {outdir} '
              f'({n_new} dibuat baru)', flush=True)
    print('SELESAI bicubic grid baru', flush=True)


if __name__ == '__main__':
    main()
