#!/usr/bin/env python3
"""EDA (exploratory data analysis) dari results/**/scores.csv.

Gambar + tabel yang dibuat (ke results/eda/):
- hist_error_<kamera>.png: distribusi error per model (varian app_MIC)
- box_error_<kamera>.png: boxplot error per model x skala
- bias_vs_scale_<kamera>.png: bias rata-rata vs skala, per model
- per_hole.csv: rata-rata error + MAE per (kamera, model, tier, skala, lubang)
- per_mode.csv: Bias/MAE/SD/MaxAE per (kamera, model, tier, skala)

Semua per kamera — tidak ada angka pooled (aturan Eril 27 Nov 2026).

Pemakaian:
    python eda.py                          # dari results/
    python eda.py results/X7/EDSR_baseline_x4/scores.csv
    python eda.py --varian app_MIC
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def collect_rows(paths, varian):
    csvs = []
    for p in paths:
        p = Path(p)
        if p.is_file() and p.suffix == ".csv":
            csvs.append(p)
        elif p.is_dir():
            csvs.extend(sorted(p.rglob("scores.csv")))
    rows = []
    for c in csvs:
        for r, d, lid in load_rows(c):
            if r.get("varian_mic", "") == varian:
                rows.append((r, d - config.GT[lid], lid))
    return rows


def plot_hist(ax, errs_by_label, title):
    for label, errs in sorted(errs_by_label.items()):
        ax.hist(errs, bins=20, alpha=0.5, label=label)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("error (mm, lawan GT pin gauge)")
    ax.set_ylabel("jumlah crop")
    ax.legend(fontsize=8)


def plot_box(ax, data_by_label, title):
    labels = sorted(data_by_label)
    ax.boxplot([data_by_label[k] for k in labels])
    ax.set_xticklabels(labels)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(title)
    ax.set_ylabel("error (mm)")
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)


def plot_bias_vs_scale(ax, bias_by_model_scale, title):
    for model, pts in sorted(bias_by_model_scale.items()):
        xs = sorted(pts)
        ax.plot(xs, [pts[x] for x in xs], marker="o", label=model)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("skala")
    ax.set_ylabel("Bias (mm)")
    ax.set_xticks([1, 2, 3, 4])
    ax.legend(fontsize=8)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", default=[str(config.RESULTS_DIR)])
    p.add_argument("--varian", default=config.MIC_VARIANT)
    p.add_argument("--out", default=str(config.RESULTS_DIR / "eda"))
    args = p.parse_args()

    rows = collect_rows(args.paths, args.varian)
    if not rows:
        print(f"Tidak ada baris {args.varian} di {args.paths} "
              f"(jalanin run_inference.py / run_all.py dulu)")
        return 1
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Baris {args.varian}: {len(rows)}")

    # Kelompokkan per kamera.
    by_cam = defaultdict(list)
    for r, err, lid in rows:
        by_cam[r["kamera"]].append((r, err, lid))

    per_mode_rows, per_hole_rows = [], []
    for kam in sorted(by_cam):
        crows = by_cam[kam]
        # --- tabel per mode ---
        g_mode = defaultdict(list)
        g_hole = defaultdict(list)
        for r, err, lid in crows:
            g_mode[(r["model"], r.get("tier", ""), r.get("skala", "?"))].append(err)
            g_hole[(r["model"], r.get("tier", ""), r.get("skala", "?"), lid)].append(err)
        for (model, tier, skala), errs in sorted(g_mode.items()):
            m = metrics(errs)
            per_mode_rows.append([kam, model, tier, skala, m["n"],
                                  f"{m['Bias']:.4f}", f"{m['MAE']:.4f}",
                                  f"{m['SD']:.4f}", f"{m['MaxAE']:.4f}",
                                  m["green"]])
        for (model, tier, skala, lid), errs in sorted(g_hole.items()):
            per_hole_rows.append([kam, model, tier, skala, lid,
                                  config.GT[lid], len(errs),
                                  f"{sum(errs) / len(errs):+.4f}",
                                  f"{sum(abs(e) for e in errs) / len(errs):.4f}"])
        # --- gambar ---
        errs_by_model = defaultdict(list)
        data_by_mode = {}
        bias_by_model_scale = defaultdict(dict)
        for (model, tier, skala), errs in sorted(g_mode.items()):
            label = f"{model} {tier}" if tier else model
            errs_by_model[label].extend(errs)
            data_by_mode[f"{label} x{skala}"] = errs
            m = metrics(errs)
            bias_by_model_scale[label][skala] = m["Bias"]
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        plot_hist(axes[0], errs_by_model, f"{kam}: distribusi error")
        plot_box(axes[1], data_by_mode, f"{kam}: error per mode")
        plot_bias_vs_scale(axes[2], bias_by_model_scale,
                           f"{kam}: Bias vs skala")
        fig.tight_layout()
        fig.savefig(out_dir / f"eda_{kam}.png", dpi=120)
        plt.close(fig)
        print(f"  {kam}: eda_{kam}.png")

    with open(out_dir / "per_mode.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kamera", "model", "tier", "skala", "n", "Bias", "MAE",
                    "SD", "MaxAE", "hijau_0.05"])
        w.writerows(per_mode_rows)
    with open(out_dir / "per_hole.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kamera", "model", "tier", "skala", "lid", "gt_mm", "n",
                    "mean_err", "MAE"])
        w.writerows(per_hole_rows)
    print(f"Tabel: {out_dir / 'per_mode.csv'}, {out_dir / 'per_hole.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
