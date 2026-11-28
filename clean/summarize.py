#!/usr/bin/env python3
"""Ringkasan hasil: tabel Bias/MAE/SD/MaxAE lawan GT baru (penggaris).

ATURAN LAPORAN (keputusan Eril 27 Nov 2026): angka dilapor PER KAMERA,
tidak pernah pooled. Script ini juga TIDAK PERNAH menampilkan angka
pooled: tiap tabel dipisah per kamera, lalu dipecah lagi per lubang
dan per skala bila diminta.

Pemakaian:
    python summarize.py                        # semua results/**/scores.csv
    python summarize.py results/X7/EDSR_baseline_x4/scores.csv
    python summarize.py --varian app_MIC      # varian MIC (default)
    python summarize.py --out results/summary.csv
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.report import load_rows, metrics  # noqa: E402


def _fmt(m):
    if m is None:
        return "   -   "
    return (f"n={m['n']:3d} Bias={m['Bias']:+.4f} MAE={m['MAE']:.4f} "
            f"SD={m['SD']:.4f} MaxAE={m['MaxAE']:.4f} "
            f"hijau(<=0.05)={m['green']}")


def table_per_camera(rows, varian):
    """Bias/MAE/SD/MaxAE per (kamera, model, tier, skala)."""
    groups = defaultdict(list)
    for r, d, lid in rows:
        if r.get("varian_mic", "") != varian:
            continue
        key = (r["kamera"], r["model"], r.get("tier", ""), r.get("skala", "?"))
        groups[key].append(d - config.GT[lid])
    return {k: metrics(v) for k, v in sorted(groups.items())}


def table_per_hole(rows, varian):
    """Rata-rata error per (kamera, model, lubang) — varian tertentu."""
    groups = defaultdict(list)
    for r, d, lid in rows:
        if r.get("varian_mic", "") != varian:
            continue
        key = (r["kamera"], r["model"], r.get("tier", ""), r.get("skala", "?"), lid)
        groups[key].append(d - config.GT[lid])
    out = {}
    for k, v in sorted(groups.items()):
        out[k] = {"n": len(v), "mean_err": sum(v) / len(v),
                  "MAE": sum(abs(e) for e in v) / len(v)}
    return out


def collect_csvs(paths):
    """Kumpulkan semua scores.csv dari path (file atau folder)."""
    csvs = []
    for p in paths:
        p = Path(p)
        if p.is_file() and p.suffix == ".csv":
            csvs.append(p)
        elif p.is_dir():
            csvs.extend(sorted(p.rglob("scores.csv")))
    return csvs


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", default=[str(config.RESULTS_DIR)],
                   help="file CSV atau folder results (default: results/)")
    p.add_argument("--varian", default=config.MIC_VARIANT)
    p.add_argument("--out", default=None, help="tulis ringkasan ke CSV ini")
    args = p.parse_args()

    csvs = collect_csvs(args.paths)
    if not csvs:
        print(f"Tidak ada scores.csv di {args.paths} "
              f"(jalanin run_inference.py / run_all.py dulu)")
        return 1
    rows = []
    for c in csvs:
        rows.extend(load_rows(c))
    print(f"Baris OK dibaca: {len(rows)} dari {len(csvs)} file "
          f"(varian {args.varian})")

    agg = table_per_camera(rows, args.varian)
    print(f"\n===== PER KAMERA (varian {args.varian}, GT penggaris) =====")
    cur_cam = None
    for (kam, model, tier, skala), m in sorted(agg.items()):
        if kam != cur_cam:
            print(f"\n-- {kam} --")
            cur_cam = kam
        tag = f"{model} {tier}" if tier else model
        print(f"  {tag:18s} x{skala:<2} {_fmt(m)}")

    holes = table_per_hole(rows, args.varian)
    print(f"\n===== PER LUBANG, rata-rata error (varian {args.varian}) =====")
    cur = None
    for (kam, model, tier, skala, lid), h in sorted(holes.items()):
        key = (kam, model, tier, skala)
        if key != cur:
            print(f"\n-- {kam} {model} {tier or ''} x{skala} --")
            cur = key
        print(f"  L{lid:02d} (GT {config.GT[lid]:5.2f}): "
              f"mean_err={h['mean_err']:+.4f} MAE={h['MAE']:.4f} (n={h['n']})")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["kamera", "model", "tier", "skala", "n", "Bias",
                        "MAE", "SD", "MaxAE", "hijau_0.05"])
            for (kam, model, tier, skala), m in sorted(agg.items()):
                w.writerow([kam, model, tier, skala, m["n"],
                            f"{m['Bias']:.4f}", f"{m['MAE']:.4f}",
                            f"{m['SD']:.4f}", f"{m['MaxAE']:.4f}",
                            m["green"]])
        print(f"\nRingkasan CSV: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
