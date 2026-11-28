#!/usr/bin/env python3
"""Ringkasan hasil PER SATU SETTING, tanpa rata-rata lintas setting.

Perintah Eril 28 Nov 2026: hitungan dipisah per satu settingan, jangan
dirata-rata. Satu setting = satu kamera + satu resolusi:
WEBCAM_720, WEBCAM_1080, WEBCAM_2K, WEBCAM_4K, X7, X3, IP17.
Tiap setting dilaporkan sendiri (Bias/MAE/SD/MaxAE/hijau), tidak ada
baris pooled, tidak ada rata-rata gabungan antar setting.

Pemakaian (di PC Eril, dari folder clean/):
    python summarize_per_setting.py
    python summarize_per_setting.py --out results/summary_per_setting.csv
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


def setting_of(r):
    """Nama setting dari satu baris skor: WEBCAM dipisah per resolusi."""
    kam = r.get("kamera", "?")
    res = (r.get("resolusi", "") or "").strip()
    if kam == "WEBCAM" and res:
        return f"WEBCAM_{res}"
    return kam


def _fmt(m):
    if m is None:
        return "   -   "
    return (f"n={m['n']:3d} Bias={m['Bias']:+.4f} MAE={m['MAE']:.4f} "
            f"SD={m['SD']:.4f} MaxAE={m['MaxAE']:.4f} "
            f"hijau(<=0.05)={m['green']}")


def collect_csvs(paths):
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
          f"(varian {args.varian}, GT penggaris)")

    # Per setting, per (model, tier, skala). Tidak ada pooled.
    groups = defaultdict(list)
    holes = defaultdict(list)
    for r, d, lid in rows:
        if r.get("varian_mic", "") != args.varian:
            continue
        s = setting_of(r)
        key = (s, r["model"], r.get("tier", ""), r.get("skala", "?"))
        groups[key].append(d - config.GT[lid])
        holes[(s, r["model"], r.get("tier", ""), r.get("skala", "?"), lid)].append(d - config.GT[lid])

    agg = {k: metrics(v) for k, v in sorted(groups.items())}
    print(f"\n===== PER SETTING (varian {args.varian}, GT penggaris) =====")
    print("Satu setting = satu kamera + satu resolusi. Tanpa rata-rata antar setting.")
    cur = None
    for (s, model, tier, skala), m in sorted(agg.items()):
        if s != cur:
            print(f"\n-- {s} --")
            cur = s
        tag = f"{model} {tier}" if tier else model
        print(f"  {tag:18s} x{skala:<2} {_fmt(m)}")

    print(f"\n===== PER LUBANG dalam tiap setting (varian {args.varian}) =====")
    cur = None
    for (s, model, tier, skala, lid), v in sorted(holes.items()):
        key = (s, model, tier, skala)
        if key != cur:
            print(f"\n-- {s} {model} {tier or ''} x{skala} --")
            cur = key
        n = len(v)
        mean_err = sum(v) / n
        mae = sum(abs(e) for e in v) / n
        print(f"  L{lid:02d} (GT {config.GT[lid]:5.2f}): "
              f"mean_err={mean_err:+.4f} MAE={mae:.4f} (n={n})")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["setting", "model", "tier", "skala", "n", "Bias",
                        "MAE", "SD", "MaxAE", "hijau_0.05"])
            for (s, model, tier, skala), m in sorted(agg.items()):
                w.writerow([s, model, tier, skala, m["n"],
                            f"{m['Bias']:.4f}", f"{m['MAE']:.4f}",
                            f"{m['SD']:.4f}", f"{m['MaxAE']:.4f}",
                            m["green"]])
        print(f"\nRingkasan CSV: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
