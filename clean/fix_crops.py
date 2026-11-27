#!/usr/bin/env python3
"""Perbaiki layout crop dari bundle Drive.

Masalah (28 Nov 2026): bundle skripsi_local_data.zip berisi crop FLAT
di data/crops/ (286 file, tanpa folder per kamera), dan zip-nya sendiri
punya folder atas 'data/', sehingga setelah fetch_data.py mengekstrak,
crop mendarat di data/data/crops/ — run_all.py tidak menemukannya di
data/plat/<kamera>/ dan 98/98 mode SKIP.

Skrip ini mencari semua *.png di bawah data/ (kecuali yang sudah benar
di data/plat/<kamera>/) lalu memindahkannya ke data/plat/<kamera>/
berdasarkan awalan nama file:
    1080_*, 2K_*, 4K_*, 720_*  ->  webcam_1080, webcam_2K, webcam_4K, webcam_720
    IP17_*, X3_*, X7_*        ->  IP17, X3, X7

Pemakaian (dari folder clean/):
    python fix_crops.py
Lalu cek: python fetch_data.py --check   (crop harus 286/286)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

PREFIX_TO_CAM = {
    "1080": "webcam_1080",
    "2K": "webcam_2K",
    "4K": "webcam_4K",
    "720": "webcam_720",
    "IP17": "IP17",
    "X3": "X3",
    "X7": "X7",
}


def main():
    moved = 0
    skipped = 0
    for png in sorted(config.DATA_DIR.rglob("*.png")):
        # Sudah di tempat yang benar: data/plat/<kamera>/*.png
        if png.parent.parent == config.PLAT_DIR:
            continue
        prefix = png.name.split("_", 1)[0]
        cam = PREFIX_TO_CAM.get(prefix)
        if cam is None:
            print(f"  LEWATI (awalan tidak dikenal): {png}")
            skipped += 1
            continue
        dest_dir = config.PLAT_DIR / cam
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / png.name
        if dest.exists():
            print(f"  sudah ada, hapus sumber: {png}")
            png.unlink()
            continue
        png.rename(dest)
        moved += 1
    have = sum(len(list((config.PLAT_DIR / c).glob("*.png")))
               for c in config.CAMERAS)
    print(f"dipindah: {moved} | dilewati: {skipped}")
    for cam in sorted(config.CAMERAS):
        n = len(list((config.PLAT_DIR / cam).glob("*.png")))
        print(f"  {cam}: {n}")
    print(f"TOTAL: {have}/{config.N_CROPS_TOTAL}")
    return 0 if have == config.N_CROPS_TOTAL else 1


if __name__ == "__main__":
    sys.exit(main())
