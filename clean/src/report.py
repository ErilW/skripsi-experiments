"""Laporan metrik lawan GT (penggaris).

Skor di CSV sudah dihitung lawan GT baru langsung (lihat scoring.py),
jadi tidak ada langkah hitung ulang. Modul ini hanya mengagregat
Bias/MAE/SD/MaxAE.

ATURAN LAPORAN (keputusan Eril 27 Nov 2026): angka dilapor PER KAMERA,
tidak pernah pooled.
"""
import csv
import statistics
from collections import defaultdict

import config

GT = config.GT


def metrics(errs):
    n = len(errs)
    if n == 0:
        return None
    bias = sum(errs) / n
    mae = sum(abs(e) for e in errs) / n
    sd = statistics.stdev(errs) if n > 1 else 0.0
    maxae = max(abs(e) for e in errs)
    green = sum(1 for e in errs if abs(e) <= 0.05)
    return {"n": n, "Bias": bias, "MAE": mae, "SD": sd,
            "MaxAE": maxae, "green": green}


def load_rows(path):
    """Baca CSV skor; hanya baris status OK."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("status", "").strip() != "OK":
                continue
            try:
                d = float(r["d_mm"])
                lid = int(r["lid"])
            except (ValueError, KeyError):
                continue
            rows.append((r, d, lid))
    return rows


def aggregate_per_camera(rows, varian="app_MIC"):
    """Bias/MAE/SD/MaxAE per (model, kamera), varian tertentu.

    Tidak ada pooled: tiap kamera dilaporkan sendiri.
    """
    groups = defaultdict(list)
    for r, d, lid in rows:
        if r.get("varian_mic", "") != varian:
            continue
        groups[(r["model"], r["kamera"])].append(d - GT[lid])
    return {k: metrics(v) for k, v in sorted(groups.items())}


def report(path, varian="app_MIC"):
    """Cetak tabel per kamera untuk satu CSV skor."""
    rows = load_rows(path)
    agg = aggregate_per_camera(rows, varian)
    print(f"\n===== {path} ({len(rows)} baris OK, varian {varian}) =====")
    print(f"{'model':12s} {'kamera':8s} {'n':>4} {'Bias':>8} {'MAE':>8} "
          f"{'SD':>7} {'MaxAE':>9} {'hijau':>5}")
    for (model, kamera), m in sorted(agg.items()):
        print(f"{model:12s} {kamera:8s} {m['n']:4d} {m['Bias']:8.4f} "
              f"{m['MAE']:8.4f} {m['SD']:7.4f} {m['MaxAE']:9.4f} "
              f"{m['green']:5d}")
    return agg


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        report(p)
